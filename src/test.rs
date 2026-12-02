use std::net::{Shutdown, TcpStream};
use std::io::{Read, Write};
use std::thread;
use std::time::Duration;
use crate::protocol::{decode_payload, CmdType, HEADER_SIZE};
use crate::protocol::encode_frame;

pub(crate) fn protocol_test() -> std::io::Result<()> {
    // 1. 只建立一次 TCP 连接
    let mut stream = TcpStream::connect("127.0.0.1:9000")?;
    println!("已连接到服务端，开始长连接通信...");

    // 2. 连续发送 3 批数据
    for batch in 1..=3 {
        let data: Vec<i32> = vec![batch * 10, batch * 20, batch * 30];
        let frame = encode_frame(CmdType::Test, &data).expect("编码失败");

        stream.write_all(&frame)?;
        stream.flush()?;
        println!("第 {} 次发送: {:?}", batch, data);

        // 3. 读取服务端回包
        let mut head = [0u8; HEADER_SIZE];
        stream.read_exact(&mut head)?;
        let data_len = u32::from_be_bytes(head[4..8].try_into().unwrap()) as usize;

        let mut body = vec![0u8; data_len];
        stream.read_exact(&mut body)?;
        let reply: Vec<i32> = decode_payload(&body).expect("解码响应失败");
        println!("收到服务端响应: {:?}", reply);

        // 模拟业务间隔
        thread::sleep(Duration::from_secs(1));
    }

    // 4. 所有业务完成，优雅关闭连接（服务端会收到 UnexpectedEof 并正常结束循环）
    println!("业务结束，主动断开长连接");
    Ok(stream.shutdown(Shutdown::Both)?)
}

pub(crate) fn get_json_test(img_path: &str) -> std::io::Result<()> {
    let json = vocab_imageprep::process_image_to_json(img_path)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
    println!("{}", json);
    Ok(())
}