//! Loopback TCP helpers with bounded timeouts for tests.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

/// Timeout for loopback TCP handshakes and test streams.
pub const TCP_TIMEOUT: Duration = Duration::from_secs(5);

/// Binds a free loopback port.
pub fn tcp_bind() -> io::Result<TcpListener> {
    TcpListener::bind("127.0.0.1:0")
}

/// Applies read and write timeouts to a test stream.
pub fn tcp_timeouts(stream: &TcpStream, wait: Duration) -> io::Result<()> {
    stream.set_read_timeout(Some(wait))?;
    stream.set_write_timeout(Some(wait))
}

/// Connects to `addr` with bounded connect and stream timeouts.
pub fn tcp_connect(addr: SocketAddr) -> io::Result<TcpStream> {
    let stream = TcpStream::connect_timeout(&addr, TCP_TIMEOUT)?;
    stream.set_nodelay(true)?;
    tcp_timeouts(&stream, TCP_TIMEOUT)?;
    Ok(stream)
}

/// Accepts one stream on `listener` before `TCP_TIMEOUT`.
fn tcp_accept(listener: &TcpListener) -> io::Result<TcpStream> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + TCP_TIMEOUT;
    let accepted = loop {
        match listener.accept() {
            Ok((stream, _)) => break Ok(stream),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break Err(ErrorKind::TimedOut.into());
                }
                thread::sleep(Duration::from_millis(2).min(left));
            }
            Err(e) => break Err(e),
        }
    };
    let _ = listener.set_nonblocking(false);
    let stream = accepted?;
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    tcp_timeouts(&stream, TCP_TIMEOUT)?;
    Ok(stream)
}

/// Both ends of one loopback stream, with bounded timeouts.
pub fn tcp_pair() -> io::Result<(TcpStream, TcpStream)> {
    let listener = tcp_bind()?;
    let addr = listener.local_addr()?;
    let caller = tcp_connect(addr)?;
    let answer = tcp_accept(&listener)?;
    Ok((caller, answer))
}

/// Status, extra headers, and body returned by `http_serve`.
pub struct HttpReply {
    pub status: &'static str,
    pub headers: Vec<String>,
    pub body: Vec<u8>,
}

/// Serves loopback HTTP/1.1 requests until `/stop`.
pub fn http_serve<F>(reply: F) -> (String, thread::JoinHandle<()>)
where
    F: Fn(&str, Option<&str>) -> HttpReply + Send + 'static,
{
    let listener = tcp_bind().expect("loopback listener");
    let addr = listener.local_addr().expect("loopback address");
    let server = thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let _ = tcp_timeouts(&stream, TCP_TIMEOUT);
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let mut lines = req.lines();
            let path = lines
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");
            if path == "/stop" {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
                break;
            }
            let range = lines.find_map(|l| {
                l.strip_prefix("Range: bytes=")
                    .or_else(|| l.strip_prefix("range: bytes="))
            });
            let resp = reply(path, range);
            let has_framing = resp.headers.iter().any(|h| {
                let low = h.to_ascii_lowercase();
                low.starts_with("content-length:") || low.starts_with("connection:")
            });
            let mut head = format!("HTTP/1.1 {}\r\n", resp.status);
            for h in &resp.headers {
                head.push_str(h);
                head.push_str("\r\n");
            }
            if !has_framing {
                head.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
            }
            head.push_str("\r\n");
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&resp.body);
        }
    });
    (format!("http://{addr}"), server)
}
