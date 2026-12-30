// External comparator for the aa16847d llama.cpp ABI. This program is never linked into Draconitic.
#include "llama.h"
#include "ggml-backend.h"
#include "llama-model-loader.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
#include <sys/resource.h>

using Timer=std::chrono::steady_clock;
static double ms(Timer::time_point t){return std::chrono::duration<double,std::milli>(Timer::now()-t).count();}
static bool mapped=false;
// Demand-map both shards on the 32 GiB host. Backend selection, allocation and calculation stay in llama.cpp.
void llama_model_loader::init_mappings(bool,llama_mlocks *locks){
    using F=void(*)(llama_model_loader*,bool,llama_mlocks*);
    static F orig=reinterpret_cast<F>(dlsym(RTLD_NEXT,"_ZN18llama_model_loader13init_mappingsEbPSt6vectorISt10unique_ptrI11llama_mlockSt14default_deleteIS2_EESaIS5_EE"));
    if(!orig)std::abort();
    mapped=true;orig(this,false,locks);
}
int main(int argc,char**argv){
    if(argc!=10){std::fprintf(stderr,"llama_compare BIN_DIR MODEL IDS_CSV PREFILL THREADS GPU_LAYERS ROUNDS KV_MODE OUTPUT_F32\n");return 2;}
    auto begin=Timer::now();
    const int pre=std::stoi(argv[4]),threads=std::stoi(argv[5]),layers=std::stoi(argv[6]),rounds=std::stoi(argv[7]);
    std::vector<llama_token> ids;std::stringstream parts(argv[3]);std::string part;
    while(std::getline(parts,part,','))ids.push_back(std::stoi(part));
    if(pre<1||pre>(int)ids.size()||rounds<1||std::filesystem::exists(argv[9]))return 2;
    ggml_backend_load_all_from_path(argv[1]);llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=layers;mp.load_mtp=false;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    auto cuda=ggml_backend_dev_by_name("CUDA0");
    if(layers>0&&!cuda)return 3;
    auto host=ggml_backend_cpu_buffer_type();
    const char *host_experts=std::getenv("DR_LLAMA_HOST_EXPERTS");
    const bool last_only=std::getenv("DR_LLAMA_LAST_ONLY")!=nullptr;
    // The Qwen4 table is a sparse gather, even when the last layers and vocabulary head are accelerated.
    llama_model_tensor_buft_override override_types[]={{"per_layer_token_embd.weight",host},{"^output.weight$",layers?ggml_backend_dev_buffer_type(cuda):host},{host_experts,host},{nullptr,nullptr}};
    mp.tensor_buft_overrides=override_types;
    auto *model=llama_model_load_from_file(argv[2],mp);if(!model||!mapped)return 3;
    auto cp=llama_context_default_params();cp.n_ctx=std::max(128,(int)ids.size());cp.n_batch=cp.n_ubatch=std::max(16,pre);cp.n_seq_max=1;
    cp.n_threads=cp.n_threads_batch=threads;cp.offload_kqv=cp.op_offload=layers>0;
    if(std::string(argv[8])=="f32"){cp.type_k=cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;}
    auto *ctx=llama_init_from_model(model,cp);if(!ctx)return 3;
    auto *batch=llama_batch_ext_init(ctx);if(!batch)return 3;
    int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::ofstream output(argv[9],std::ios::binary);
    std::printf("{\"open_ms\":%.6f,\"vocab\":%d,\"threads\":%d,\"gpu_layers\":%d,\"rounds\":[",ms(begin),vocab,threads,layers);
    for(int r=0;r<rounds;r++){
        if(r){llama_memory_clear(llama_get_memory(ctx),true);std::printf(",");}
        std::printf("[");
        for(int pos=0;pos<(int)ids.size();){
            int n=pos==0?pre:1;auto t=Timer::now();llama_batch_ext_clear(batch);
            for(int i=0;i<n;i++){
                auto ix=llama_batch_ext_add_token(batch,0,ids[pos+i]);auto p=pos+i;
                if(ix<0||!llama_batch_ext_set_output_logits(batch,ix,!last_only||i==n-1)||!llama_batch_ext_set_pos(batch,ix,&p))return 3;
            }
            if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))return 3;
            llama_synchronize(ctx);
            const float *row=llama_get_logits_ith(ctx,n-1);if(!row)return 3;
            auto best=std::max_element(row,row+vocab)-row;auto end=ms(t);
            std::printf("%s{\"ms\":%.6f,\"argmax\":%ld}",pos?",":"",end,(long)best);
            if(!r)for(int i=last_only?n-1:0;i<n;i++)output.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx,i)),vocab*4);
            pos+=n;
        }
        std::printf("]");
    }
    struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
    std::printf("],\"peak_rss_bytes\":%ld}\n",usage.ru_maxrss*1024L);
    llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();return output?0:4;
}
