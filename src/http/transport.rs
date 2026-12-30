//! One bounded HTTP/1.x request per loopback connection. Frontend threads
//! own their accepted sockets through the final write, including during prefill.
use std::{
    io::{self, BufRead, BufReader, ErrorKind, Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    os::{fd::AsRawFd, unix::net::UnixStream},
    time::{Duration, Instant},
};

const BODY: usize = 1 << 20;
pub(super) const fn body_limit(document: bool) -> usize {
    if document { 16 * BODY } else { BODY }
}
const HEADERS: usize = 16 << 10;
const CHUNK_FRAMING: usize = 64 << 10;
const UPLOAD: Duration = Duration::from_secs(10);
const WRITE: Duration = Duration::from_secs(5);

pub(super) struct Server {
    listener: TcpListener,
    max_body: usize,
    wake: UnixStream,
    signal: UnixStream,
}

pub(super) struct Request {
    socket: TcpStream,
    method: String,
    url: String,
    body: Vec<u8>,
}

impl Server {
    pub(super) fn bind(port: u16, document: bool) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        listener.set_nonblocking(true)?;
        let (wake, signal) = UnixStream::pair()?;
        Ok(Self {
            listener,
            max_body: body_limit(document),
            wake,
            signal,
        })
    }
    pub(super) fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }
    pub(super) fn unblock(&self) {
        // Persistent EOF wakes all pollers. No one consumes the signal.
        let _ = self.signal.shutdown(Shutdown::Write);
    }
    pub(super) fn recv(&self) -> io::Result<Request> {
        loop {
            wait(&self.listener, &self.wake, None)?;
            let mut socket = match self.listener.accept() {
                Ok((socket, _)) => socket,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock
                            | ErrorKind::Interrupted
                            | ErrorKind::ConnectionAborted
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            };
            if socket.set_write_timeout(Some(WRITE)).is_err()
                || socket.set_nonblocking(true).is_err()
            {
                continue;
            }
            let parsed = read_request(&socket, &self.wake, Instant::now() + UPLOAD, self.max_body);
            if socket.set_nonblocking(false).is_err() {
                continue;
            }
            match parsed {
                Ok((method, url, body)) => {
                    return Ok(Request {
                        socket,
                        method,
                        url,
                        body,
                    });
                }
                Err(Bad(status)) => {
                    let body = serde_json::json!({
                        "error": {"message": reason(status), "type": "invalid_request_error"}
                    })
                    .to_string();
                    let _ = reply(&mut socket, status, body.as_bytes());
                }
            }
        }
    }
}

fn poll(stream: &impl AsRawFd, events: i16) -> libc::pollfd {
    libc::pollfd {
        fd: stream.as_raw_fd(),
        events,
        revents: 0,
    }
}

fn ready(fds: &mut [libc::pollfd], millis: i32) -> io::Result<bool> {
    // SAFETY: the descriptor array is writable and its sockets remain borrowed.
    let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, millis) };
    if n < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(n > 0)
    }
}

fn wait(fd: &impl AsRawFd, wake: &UnixStream, deadline: Option<Instant>) -> io::Result<()> {
    let mut fds = [poll(fd, libc::POLLIN), poll(wake, libc::POLLIN)];
    loop {
        let timeout = match deadline {
            None => -1,
            Some(end) => {
                end.checked_duration_since(Instant::now())
                    .ok_or(ErrorKind::TimedOut)?
                    .as_millis() as i32
                    + 1
            }
        };
        match ready(&mut fds, timeout) {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
            Ok(false) => return Err(ErrorKind::TimedOut.into()),
            Ok(true) if fds[1].revents != 0 => return Err(ErrorKind::BrokenPipe.into()),
            Ok(true) => return Ok(()),
        }
    }
}

impl Request {
    pub(super) fn method(&self) -> &str {
        &self.method
    }
    pub(super) fn url(&self) -> &str {
        &self.url
    }
    pub(super) fn body(&self) -> &[u8] {
        &self.body
    }
    pub(super) fn writer(&mut self) -> &mut TcpStream {
        &mut self.socket
    }
    pub(super) fn respond(&mut self, status: u16, body: &[u8]) -> io::Result<()> {
        reply(&mut self.socket, status, body)
    }

    /// The local protocol treats a peer FIN as cancellation. POLLRDHUP also
    /// sees a hangup behind unread bytes without consuming any client data.
    pub(super) fn alive(&self) -> io::Result<bool> {
        alive(&self.socket)
    }
}
pub(super) fn alive(socket: &TcpStream) -> io::Result<bool> {
    let mut fds = [poll(socket, libc::POLLRDHUP)];
    loop {
        match ready(&mut fds, 0) {
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            result => return result.map(|closed| !closed),
        }
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        411 => "Length Required",
        413 => "Content Too Large",
        417 => "Expectation Failed",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Response",
    }
}

fn reply(socket: &mut TcpStream, status: u16, body: &[u8]) -> io::Result<()> {
    write!(
        socket,
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    )?;
    socket.write_all(body)
}

struct Incoming<'a> {
    socket: &'a TcpStream,
    wake: &'a UnixStream,
    deadline: Instant,
}
impl Read for Incoming<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            wait(self.socket, self.wake, Some(self.deadline))?;
            match self.socket.read(buf) {
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                result => return result,
            }
        }
    }
}

#[derive(Debug)]
struct Bad(u16);
impl From<io::Error> for Bad {
    fn from(e: io::Error) -> Self {
        Self(match e.kind() {
            ErrorKind::TimedOut => 408,
            ErrorKind::BrokenPipe => 503,
            _ => 400,
        })
    }
}

fn line(reader: &mut impl BufRead, dst: &mut Vec<u8>, remaining: &mut usize) -> Result<usize, Bad> {
    let n = reader
        .take((*remaining + 1) as u64)
        .read_until(b'\n', dst)?;
    *remaining = remaining.checked_sub(n).ok_or(Bad(431))?;
    if n < 2 || !dst.ends_with(b"\r\n") {
        return Err(Bad(400));
    }
    Ok(n)
}

/// Whether `localhost`, `127.0.0.1` or `[::1]` is named, with or without a port.
fn local(authority: &[u8]) -> bool {
    let Ok(authority) = std::str::from_utf8(authority) else {
        return false;
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !port.contains(']') => (host, Some(port)),
        _ => (authority, None),
    };
    (host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]")
        && port.is_none_or(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether a page served by this computer sent the request.
fn local_origin(origin: &[u8]) -> bool {
    [&b"http://"[..], b"https://"]
        .iter()
        .any(|scheme| origin.strip_prefix(*scheme).is_some_and(local))
}

fn read_request(
    mut socket: &TcpStream,
    wake: &UnixStream,
    deadline: Instant,
    limit: usize,
) -> Result<(String, String, Vec<u8>), Bad> {
    let mut reader = BufReader::new(Incoming {
        socket,
        wake,
        deadline,
    });
    let mut head = Vec::new();
    let mut left = HEADERS;
    while line(&mut reader, &mut head, &mut left)? > 2 {}
    let mut storage = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut storage);
    match req.parse(&head) {
        Ok(httparse::Status::Complete(n)) if n == head.len() => (),
        Err(httparse::Error::TooManyHeaders) => return Err(Bad(431)),
        _ => return Err(Bad(400)),
    }
    let method = req.method.ok_or(Bad(400))?;
    let path = req.path.ok_or(Bad(400))?;
    let mut length = None;
    let mut chunked = false;
    let mut expect = false;
    let mut host = false;
    for h in req.headers.iter() {
        if h.name.eq_ignore_ascii_case("Content-Length") {
            if length.is_some()
                || chunked
                || h.value.is_empty()
                || !h.value.iter().all(u8::is_ascii_digit)
            {
                return Err(Bad(400));
            }
            length = Some(
                std::str::from_utf8(h.value)
                    .map_err(|_| Bad(400))?
                    .parse::<usize>()
                    .map_err(|_| Bad(413))?,
            );
        } else if h.name.eq_ignore_ascii_case("Transfer-Encoding") {
            if chunked
                || length.is_some()
                || req.version != Some(1)
                || !h.value.eq_ignore_ascii_case(b"chunked")
            {
                return Err(Bad(400));
            }
            chunked = true;
        } else if h.name.eq_ignore_ascii_case("Expect") {
            if expect || req.version != Some(1) || !h.value.eq_ignore_ascii_case(b"100-continue") {
                return Err(Bad(417));
            }
            expect = true;
        } else if h.name.eq_ignore_ascii_case("Host") {
            if host || h.value.is_empty() {
                return Err(Bad(400));
            }
            // A web page can point its own domain at 127.0.0.1. The browser
            // still sends that domain here.
            if !local(h.value) {
                return Err(Bad(403));
            }
            host = true;
        } else if h.name.eq_ignore_ascii_case("Origin") && !local_origin(h.value) {
            return Err(Bad(403));
        }
    }
    if !host && req.version == Some(1) {
        return Err(Bad(400));
    }
    if !chunked && length.is_none() && method == "POST" {
        return Err(Bad(411));
    }
    let n = length.unwrap_or(0);
    if n > limit {
        return Err(Bad(413));
    }
    if expect {
        socket.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let body = if chunked {
        read_chunks(&mut reader, limit)?
    } else {
        let mut bytes = vec![0; n];
        reader.read_exact(&mut bytes)?;
        bytes
    };
    Ok((method.to_owned(), path.to_owned(), body))
}

fn read_chunks(reader: &mut impl BufRead, limit: usize) -> Result<Vec<u8>, Bad> {
    let mut body = Vec::new();
    let mut left = CHUNK_FRAMING;
    let mut header = Vec::new();
    loop {
        header.clear();
        line(reader, &mut header, &mut left)?;
        let Ok(httparse::Status::Complete((used, size))) = httparse::parse_chunk_size(&header)
        else {
            return Err(Bad(400));
        };
        if !header[0].is_ascii_hexdigit() || used != header.len() {
            return Err(Bad(400));
        }
        let start = body.len();
        if size > (limit - start) as u64 {
            return Err(Bad(413));
        }
        let end = start + size as usize;
        body.resize(end, 0);
        reader.read_exact(&mut body[start..])?;
        let mut crlf = [0; 2];
        reader.read_exact(&mut crlf)?;
        // The local JSON protocol accepts no trailing header fields.
        if crlf != *b"\r\n" {
            return Err(Bad(400));
        }
        if size == 0 {
            return Ok(body);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn connect(server: &Server, data: &[u8]) -> TcpStream {
        let mut stream = TcpStream::connect(server.local_addr().unwrap()).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream.write_all(data).unwrap();
        stream
    }

    const GET: &[u8] = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const POST: &str = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n";

    #[test]
    fn disconnect_before_output_and_with_unread_bytes() {
        let server = Server::bind(0, false).unwrap();
        assert!(server.local_addr().unwrap().ip().is_loopback());
        for unread in [false, true] {
            let mut client = connect(&server, GET);
            let mut req = server.recv().unwrap();
            assert!(req.alive().unwrap());
            assert_eq!((req.method(), req.url()), ("GET", "/v1/models"));
            assert_eq!(req.writer().write_timeout().unwrap(), Some(WRITE));
            if unread {
                client.write_all(b"x").unwrap();
                req.writer()
                    .set_read_timeout(Some(Duration::from_secs(1)))
                    .unwrap();
                assert!(req.alive().unwrap());
                let mut byte = [0];
                assert_eq!(req.writer().peek(&mut byte).unwrap(), 1);
                assert_eq!(byte, [b'x']);
            }
            drop(client);
            let until = Instant::now() + Duration::from_secs(1);
            while req.alive().unwrap() {
                assert!(Instant::now() < until);
                thread::yield_now();
            }
        }
    }

    #[test]
    fn bad_framing_and_oversize_do_not_consume_the_next_slot() {
        let server = Server::bind(0, false).unwrap();
        let cases = [
            ("Content-Length: 0\r\ncontent-Length: 1\r\n\r\n", 400),
            (
                "Content-Length: 0\r\nTransfer-Encoding: chunked\r\n\r\n",
                400,
            ),
            (
                "Transfer-Encoding: chunked\r\nContent-Length: 0\r\n\r\n",
                400,
            ),
            ("Transfer-Encoding: gzip, chunked\r\n\r\n", 400),
            ("Content-Length: +0\r\n\r\n", 400),
            (
                "Content-Length: 1048577\r\nExpect: 100-continue\r\n\r\n",
                413,
            ),
            ("Transfer-Encoding: Chunked\r\n\r\n100001\r\n", 413),
            (
                "Transfer-Encoding: Chunked\r\n\r\n2\r\n{}\r\nfFFFF\r\n",
                413,
            ),
            ("Transfer-Encoding: chunked\r\n\r\n1\r\nx00", 400),
            ("Transfer-Encoding: chunked\r\n\r\n;bad\r\n\r\n", 400),
            ("Expect: other\r\n\r\n", 417),
            ("\r\n", 411),
        ];
        let mut clients: Vec<_> = cases
            .into_iter()
            .map(|(headers, code)| {
                (
                    connect(&server, format!("{POST}{headers}").as_bytes()),
                    code,
                )
            })
            .collect();
        let truncated = connect(
            &server,
            format!("{POST}Content-Length: 5\r\n\r\n{{}}").as_bytes(),
        );
        truncated.shutdown(Shutdown::Write).unwrap();
        clients.push((truncated, 400));
        let over = format!("{POST}X: {}", "a".repeat(HEADERS + 1 - POST.len() - 3));
        clients.push((connect(&server, over.as_bytes()), 431));
        let mut ok = connect(&server, GET);
        let mut req = server.recv().unwrap();
        assert_eq!(req.method(), "GET");
        req.respond(200, b"{}").unwrap();
        drop(req);
        for (mut client, code) in clients {
            let mut reply = String::new();
            client.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with(&format!("HTTP/1.1 {code} ")), "{reply}");
        }
        let mut reply = String::new();
        ok.read_to_string(&mut reply).unwrap();
        assert!(reply.contains("Content-Length: 2\r\nConnection: close\r\n\r\n{}"));
    }

    fn status(server: &Server, request: &str) -> String {
        let mut refused = connect(server, request.as_bytes());
        // Refusals are answered inside `recv`, which then waits for this one.
        let _next = connect(server, GET);
        let mut req = server.recv().unwrap();
        if req.url() == "/asked" {
            req.respond(200, b"{}").unwrap();
            drop(req);
            server.recv().unwrap();
        }
        let mut reply = String::new();
        refused.read_to_string(&mut reply).unwrap();
        reply[9..12].to_owned()
    }

    #[test]
    fn only_this_computer_may_be_named_as_host() {
        let server = Server::bind(0, false).unwrap();
        for (host, code) in [
            ("localhost", "200"),
            ("LocalHost:8080", "200"),
            ("127.0.0.1", "200"),
            ("127.0.0.1:41999", "200"),
            ("[::1]", "200"),
            ("[::1]:8080", "200"),
            ("evil.example", "403"),
            ("evil.example:8080", "403"),
            ("localhost.evil.example:8080", "403"),
            ("127.0.0.1.evil.example", "403"),
            ("evil.example@127.0.0.1", "403"),
            ("localhost:8080@evil.example", "403"),
            ("localhost:80x", "403"),
            ("192.168.1.2:8080", "403"),
            ("0.0.0.0:8080", "403"),
        ] {
            let request = format!("GET /asked HTTP/1.1\r\nHost: {host}\r\n\r\n");
            assert_eq!(status(&server, &request), code, "{host}");
        }
    }

    #[test]
    fn a_page_from_elsewhere_is_refused() {
        let server = Server::bind(0, false).unwrap();
        for (origin, code) in [
            ("http://localhost:3000", "200"),
            ("http://127.0.0.1", "200"),
            ("https://[::1]:8443", "200"),
            ("https://evil.example", "403"),
            ("http://localhost.evil.example", "403"),
            ("https://127.0.0.1:8080.evil.example", "403"),
            ("null", "403"),
            ("file://", "403"),
        ] {
            let request = format!(
                "POST /asked HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nOrigin: {origin}\r\nContent-Length: 0\r\n\r\n"
            );
            assert_eq!(status(&server, &request), code, "{origin}");
        }
    }

    #[test]
    fn chunked_and_exact_limit_body() {
        let server = Server::bind(0, false).unwrap();
        let _client = connect(
            &server,
            format!("{POST}Transfer-Encoding: Chunked\r\n\r\n1;a=b\r\n{{\r\n1\r\n}}\r\n0\r\n\r\n")
                .as_bytes(),
        );
        assert_eq!(server.recv().unwrap().body(), b"{}");
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut c = connect(
                    &server,
                    format!("{POST}Content-Length: {BODY}\r\n\r\n").as_bytes(),
                );
                c.write_all(&vec![b' '; BODY]).unwrap();
            });
            assert_eq!(server.recv().unwrap().body().len(), BODY);
        });
    }

    #[test]
    fn document_limit_applies_to_both_framings_and_releases_socket() {
        let server = Server::bind(0, true).unwrap();
        let max = body_limit(true);
        assert_eq!(max, 16 << 20);
        let mut oversize = connect(
            &server,
            format!(
                "{POST}Content-Length: {}\r\nExpect: 100-continue\r\n\r\n",
                max + 1
            )
            .as_bytes(),
        );
        let mut chunks = connect(
            &server,
            format!("{POST}Transfer-Encoding: chunked\r\n\r\n1\r\nx\r\n{max:x}\r\n").as_bytes(),
        );
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut client = connect(
                    &server,
                    format!("{POST}Content-Length: {max}\r\n\r\n").as_bytes(),
                );
                client.write_all(&vec![b'x'; max]).unwrap();
            });
            assert_eq!(server.recv().unwrap().body().len(), max);
        });
        for client in [&mut oversize, &mut chunks] {
            let mut reply = String::new();
            client.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 413 "));
        }
    }

    #[test]
    fn worker_exit_wakes_every_accept_and_a_partial_upload() {
        let server = Server::bind(0, false).unwrap();
        thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| scope.spawn(|| server.recv().is_err()))
                .collect();
            let mut client = connect(
                &server,
                format!("{POST}Expect: 100-continue\r\nContent-Length: 10\r\n\r\n").as_bytes(),
            );
            let mut interim = [0; 25];
            client.read_exact(&mut interim).unwrap();
            assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
            let start = Instant::now();
            server.unblock();
            for t in threads {
                assert!(t.join().unwrap());
            }
            assert!(start.elapsed() < Duration::from_secs(2));
        });
        server.unblock();
        assert!(server.recv().is_err());
    }

    #[test]
    fn unfinished_upload_expires() {
        let server = Server::bind(0, false).unwrap();
        let _client = connect(
            &server,
            format!("{POST}Content-Length: 10\r\n\r\na").as_bytes(),
        );
        let (socket, _) = server.listener.accept().unwrap();
        socket.set_nonblocking(true).unwrap();
        assert!(matches!(
            read_request(
                &socket,
                &server.wake,
                Instant::now() + Duration::from_millis(10),
                BODY
            ),
            Err(Bad(408))
        ));
    }
}
