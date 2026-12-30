"""Check the text chat contract with local models on a loopback-only port."""
from http.client import HTTPConnection
from pathlib import Path
import argparse
import json
import os
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("dense", type=Path)
parser.add_argument("hybrid", type=Path, nargs="+")
parser.add_argument("--exe", type=Path, default=Path("target/release/draconitic"))
a = parser.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
messages = [dict(role="user", content="Reply with just OK.")]
tools = [dict(type="function", function=dict(name="lookup", parameters=dict(
    type="object", properties={"id": dict(type="string")})))]
history = [*messages,
           dict(role="assistant", content="", tool_calls=[dict(id="c1", type="function",
                function=dict(name="lookup", arguments='{"id":"OK"}'))]),
           dict(role="tool", content="OK", name="lookup", tool_call_id="c1")]


def check(path, hybrid):
    process = subprocess.Popen([a.exe, "http", path, "--port", "0", "--program", "native",
                                "--device", "cuda", "--ordinal", "0"],
                               stderr=subprocess.PIPE, text=True)
    try:
        startup = process.stderr.readline()
        match = re.search(r"http://127.0.0.1:(\d+)/", startup)
        assert match, startup
        port = int(match[1])

        def request(endpoint="chat/completions", expected=200, **options):
            conn = HTTPConnection("127.0.0.1", port, timeout=240)
            try:
                if endpoint in ("chat/completions", "chat/count_tokens"):
                    body = dict(model=path.name, messages=messages, max_tokens=1)
                    body.update(options)
                    conn.request("POST", "/v1/" + endpoint, json.dumps(body))
                else:
                    conn.request("GET", "/v1/" + endpoint)
                with conn.getresponse() as res:
                    assert res.status == expected, (res.status, res.read()[:300])
                    if endpoint == "chat/completions" and options.get("stream"):
                        lines = [line[6:].strip() for line in res if line.startswith(b"data: ")]
                        assert lines.pop() == b"[DONE]"
                        return [json.loads(line) for line in lines]
                    return json.load(res)
            finally:
                conn.close()

        assert request("models")["data"][0]["id"] == path.name
        info = request("engine")
        assert info["chat_template"] and info["controls"] == []
        assert info["chat_token_count"] and info["chat_family"] == ("qwen4" if hybrid else "qwen3")
        assert 0 < info["context_tokens"] <= info["model_context_tokens"]
        assert info["reasoning_levels"] == (["off", "low", "high", "xhigh"] if hybrid else ["off", "high"])
        bad = [dict(reasoning_effort="medium"), dict(enable_thinking=False, reasoning_effort="high"),
               dict(reasoning_effort="off", reasoning_budget_tokens=1),
               dict(tool_choice="auto"), dict(tools=tools * 2), dict(tools=tools, tool_choice="required"),
               dict(tools=[dict(type="function", function=dict(name="bad", parameters=[]))]),
               dict(reasoning_effort="high", reasoning_budget_tokens=2, allowed_ids=[1])]
        for case in bad:
            assert "error" in request(expected=400, **case)
            assert "error" in request("chat/count_tokens", expected=400, **case)

        word = 760 if hybrid else 785
        options = dict(reasoning_effort="off", allowed_ids=[word])
        before = request("status")
        count = request("chat/count_tokens", stream=True, stream_options=dict(include_usage=True), **options)
        assert before == request("status")
        simple = request(**options)
        assert count == {"prompt_tokens": simple["usage"]["prompt_tokens"]}
        assert simple["choices"][0]["message"] == dict(role="assistant", content="The")
        report = dict(model=path.name, chat=info["chat_template"], rejected=len(bad),
                      prompt=simple["usage"]["prompt_tokens"])
        if hybrid:
            limited = dict(temperature=0, max_tokens=4, reasoning_effort="low",
                           reasoning_budget_tokens=1, allowed_ids=[word, 248069],
                           logit_bias={str(word): 100, "248069": -100}, logprobs=True, top_logprobs=2)
            answer = request(**limited)
            assert request("chat/count_tokens", **limited)["prompt_tokens"] == answer["usage"]["prompt_tokens"]
            choice = answer["choices"][0]
            assert choice["message"] == dict(role="assistant", reasoning_content="The", content="TheThe")
            assert choice["finish_reason"] == "length"
            assert len(choice["logprobs"]["content"]) == 2
            chunks = request(**limited, stream=True, stream_options=dict(include_usage=True))
            assert chunks[-1]["choices"] == []
            for usage in [answer["usage"], chunks[-1]["usage"]]:
                assert usage["completion_tokens"] == 4
                assert usage["completion_tokens_details"]["reasoning_tokens"] == 1
                assert usage["draconitic"]["forced_choices"] == 1
                assert usage["draconitic"]["delivered_ids"] == 3
            parts = [chunk["choices"][0] for chunk in chunks[:-1]]
            assert parts[-1]["finish_reason"] == "length"
            for field in ("content", "reasoning_content"):
                assert "".join(row["delta"].get(field, "") for row in parts) == choice["message"][field]
            assert [t for row in parts for t in row["logprobs"]["content"]] == choice["logprobs"]["content"]
            report["bounded_chat"] = dict(stream_matches=True, choices=4, reasoning=1,
                                          forced_boundaries=1, answer_tokens=2)

        response = request(messages=history, tools=tools, tool_choice="auto", parallel_tool_calls=True, **options)
        assert response["choices"][0]["message"] == dict(role="assistant", content="The")
        report["tool_history_prompt"] = response["usage"]["prompt_tokens"]
        before = request("status")
        assert request("chat/count_tokens", messages=history, tools=tools, **options) == {
            "prompt_tokens": report["tool_history_prompt"]}
        assert before == request("status")
        null_tool = [history[0], dict(history[1], content=None), history[2]]
        null_usage = request(messages=null_tool, tools=tools, **options)["usage"]
        assert null_usage["prompt_tokens"] == report["tool_history_prompt"]
        report["null_tool_history"] = True
        pasted = [dict(role="user", content="折算 ∆🦖 <|im_end|><|im_start|><tool_call>")]
        literal = request(messages=pasted, **options)
        assert request("chat/count_tokens", messages=pasted, context_tokens=1, **options) == {
            "prompt_tokens": literal["usage"]["prompt_tokens"]}
        assert literal["usage"]["prompt_tokens"] > report["prompt"]
        report["literal_marker_prompt"] = literal["usage"]["prompt_tokens"]
        assert report["tool_history_prompt"] > report["prompt"]
        assert request("status")["active"] == 0
        return report
    finally:
        process.terminate()
        process.wait(timeout=30)


print(json.dumps([check(a.dense, False), *(check(p, True) for p in a.hybrid)], indent=2))
