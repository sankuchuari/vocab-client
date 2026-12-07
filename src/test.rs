use std::net::{Shutdown, TcpStream};
use std::io::{Read, Write};
use std::thread;
use std::time::{Duration, Instant};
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

use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct ParsedVocabItem {
    pub word: String,
    pub entries: Vec<(Option<String>, String)>,
}

#[derive(Debug, Clone)]
struct OcrBox {
    text: String,
    x_min: f32,
    x_max: f32,
    y_center: f32,
    height: f32,
}

fn collect_ocr_boxes(val: &Value, out: &mut Vec<OcrBox>) {
    match val {
        Value::Array(arr) => {
            for item in arr {
                collect_ocr_boxes(item, out);
            }
        }
        Value::Object(map) => {
            // 1. 兼容 PaddleOCR 常见的并行数组结构：{ "rec_texts": [...], "dt_polys": [...] }
            if let (Some(Value::Array(texts)), Some(Value::Array(polys))) = (
                map.get("rec_texts").or_else(|| map.get("texts")),
                map.get("dt_polys")
                    .or_else(|| map.get("rec_boxes"))
                    .or_else(|| map.get("boxes")),
            ) {
                for (t, p) in texts.iter().zip(polys.iter()) {
                    if let (Some(s), Some((x_min, x_max, y_min, y_max))) =
                        (t.as_str(), parse_box_bounds(p))
                    {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            out.push(OcrBox {
                                text: trimmed.to_string(),
                                x_min,
                                x_max,
                                y_center: (y_min + y_max) * 0.5,
                                height: (y_max - y_min).max(1.0),
                            });
                        }
                    }
                }
                return;
            }

            // 2. 兼容单条对象结构：遍历所有字段，自动匹配任意名字的文本字段和任意名字的坐标字段
            let mut found_text: Option<String> = None;
            let mut found_bounds: Option<(f32, f32, f32, f32)> = None;

            for v in map.values() {
                if found_text.is_none() {
                    if let Some(s) = v.as_str() {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            found_text = Some(trimmed.to_string());
                        }
                    }
                }
                if found_bounds.is_none() {
                    if let Some(bounds) = parse_box_bounds(v) {
                        found_bounds = Some(bounds);
                    }
                }
            }

            if let (Some(text), Some((x_min, x_max, y_min, y_max))) = (found_text, found_bounds) {
                out.push(OcrBox {
                    text,
                    x_min,
                    x_max,
                    y_center: (y_min + y_max) * 0.5,
                    height: (y_max - y_min).max(1.0),
                });
                return;
            }

            // 3. 继续递归子对象
            for v in map.values() {
                collect_ocr_boxes(v, out);
            }
        }
        _ => {}
    }
}

fn parse_box_bounds(v: &Value) -> Option<(f32, f32, f32, f32)> {
    let arr = v.as_array()?;
    if arr.len() == 4 && arr[0].is_number() {
        // [x1, y1, x2, y2] 格式
        let x1 = arr[0].as_f64()? as f32;
        let y1 = arr[1].as_f64()? as f32;
        let x2 = arr[2].as_f64()? as f32;
        let y2 = arr[3].as_f64()? as f32;
        return Some((x1.min(x2), x1.max(x2), y1.min(y2), y1.max(y2)));
    }

    // [[x0, y0], [x1, y1], ...] 四点或多点多边形格式
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for pt in arr {
        if let Some(pair) = pt.as_array() {
            if pair.len() >= 2 {
                if let (Some(x), Some(y)) = (pair[0].as_f64(), pair[1].as_f64()) {
                    xs.push(x as f32);
                    ys.push(y as f32);
                }
            }
        }
    }
    if xs.is_empty() {
        return None;
    }
    let x_min = xs.iter().copied().fold(f32::INFINITY, f32::min);
    let x_max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let y_min = ys.iter().copied().fold(f32::INFINITY, f32::min);
    let y_max = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    Some((x_min, x_max, y_min, y_max))
}

fn clean_meaning(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    loop {
        let trimmed = s
            .trim_end_matches(|c: char| {
                matches!(
                    c,
                    'V' | 'v' | '√' | '✔' | '✓' | '·' | '•' | '・' | '、' | '.' | ',' | ' '
                )
            })
            .to_string();
        if trimmed.len() == s.len() {
            break;
        }
        s = trimmed;
    }
    s
}

fn clean_word(raw: &str) -> String {
    raw.trim_end_matches(|c: char| matches!(c, '/' | '\\' | '.' | '、' | ' '))
        .trim()
        .to_string()
}

fn sort_and_merge_boxes(mut boxes: Vec<OcrBox>) -> Vec<String> {
    static CN_RE: OnceLock<Regex> = OnceLock::new();
    let cn_re = CN_RE.get_or_init(|| Regex::new(r"[\u{4e00}-\u{9fa5}]").unwrap());

    // 1. 按垂直 y_center 从上到下排序
    boxes.sort_by(|a, b| {
        let tol = a.height.min(b.height) * 0.5;
        if (a.y_center - b.y_center).abs() <= tol {
            a.x_min.total_cmp(&b.x_min)
        } else {
            a.y_center.total_cmp(&b.y_center)
        }
    });

    // 2. 分离“主词条框（含英文字母）”和“纯中文续行框（不含英文字母且含汉字）”
    let mut main_boxes: Vec<OcrBox> = Vec::new();
    let mut cont_boxes: Vec<OcrBox> = Vec::new();

    for b in boxes {
        let has_ascii = b.text.chars().any(|c| c.is_ascii_alphabetic());
        let has_cn = cn_re.is_match(&b.text);
        if has_ascii {
            main_boxes.push(b);
        } else if has_cn && b.text.chars().count() <= 20 {
            cont_boxes.push(b);
        }
    }

    // 3. 每个纯中文续行框，抬头寻找在它上方（y_center 更小）且垂直距离最近的 main_box
    for cont in cont_boxes {
        let mut best_idx: Option<usize> = None;
        let mut min_dy = f32::INFINITY;

        for (idx, main) in main_boxes.iter().enumerate() {
            let dy = cont.y_center - main.y_center;
            // 必须在 main_box 下方（dy > 0），且垂直距离不超过 2.5 倍行高，水平方向有交集
            let x_overlap = cont.x_min < main.x_max && cont.x_max > main.x_min;
            if dy > 0.0 && dy < main.height * 2.5 && x_overlap && dy < min_dy {
                min_dy = dy;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            main_boxes[idx].text = format!(
                "{}{}",
                clean_meaning(&main_boxes[idx].text),
                cont.text.trim()
            );
            // 更新该主框的底部 y_center，支持连续两行纯中文续行（如 "最初；在刚" -> "开始的时候"）
            main_boxes[idx].y_center = cont.y_center;
        }
    }

    main_boxes.into_iter().map(|b| b.text).collect()
}


fn parse_ocr_line(raw_line: &str) -> Option<ParsedVocabItem> {
    static PHONETIC_RE: OnceLock<Regex> = OnceLock::new();
    static POS_RE: OnceLock<Regex> = OnceLock::new();
    static CN_RE: OnceLock<Regex> = OnceLock::new();

    let phonetic_re = PHONETIC_RE.get_or_init(|| Regex::new(r"[/\[][^/\]]{1,40}[/\]]").unwrap());
    let pos_re = POS_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[\s/])(vt|vi|adj|adv|prep|conj|pron|num|art|phr|aux|n|v)[\.、]\s*")
            .unwrap()
    });
    let cn_re = CN_RE.get_or_init(|| Regex::new(r"[\u{4e00}-\u{9fa5}]").unwrap());

    let cleaned = raw_line.replace(['✔', '✓', '√', '•', '·', '・'], " ");
    let no_phonetic = phonetic_re.replace_all(&cleaned, " ");
    let compact: String = no_phonetic.split_whitespace().collect::<Vec<_>>().join(" ");

    let has_ascii_alpha = compact.chars().any(|c| c.is_ascii_alphabetic());
    let cn_match = cn_re.find(&compact)?;
    if !has_ascii_alpha {
        return None;
    }

    let pos_matches: Vec<_> = pos_re.find_iter(&compact).collect();
    if !pos_matches.is_empty() {
        let word = clean_word(&compact[..pos_matches[0].start()]);
        if word.is_empty() || word.split_whitespace().count() > 6 {
            return None;
        }

        let mut entries = Vec::with_capacity(pos_matches.len());
        for i in 0..pos_matches.len() {
            let raw_pos = pos_matches[i].as_str().trim().trim_start_matches('/');
            let pos_core = raw_pos
                .trim_end_matches(|c: char| c == '.' || c == '、')
                .to_lowercase();
            let pos_str = format!("{}.", pos_core);

            let start = pos_matches[i].end();
            let end = if i + 1 < pos_matches.len() {
                pos_matches[i + 1].start()
            } else {
                compact.len()
            };
            let meaning = clean_meaning(&compact[start..end]);
            if !meaning.is_empty() {
                entries.push((Some(pos_str), meaning));
            }
        }

        if entries.is_empty() {
            return None;
        }
        return Some(ParsedVocabItem { word, entries });
    }

    let word = clean_word(&compact[..cn_match.start()]);
    let meaning = clean_meaning(&compact[cn_match.start()..]);
    if word.is_empty() || meaning.is_empty() || word.split_whitespace().count() > 6 {
        return None;
    }

    Some(ParsedVocabItem {
        word,
        entries: vec![(None, meaning)],
    })
}

pub(crate) fn get_json_test(img_path: &str) -> std::io::Result<()> {

    vocab_imageprep::warmup().expect("模型预热失败");

    let json = vocab_imageprep::process_image_to_json(img_path)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

    let root: Value = serde_json::from_str(&json)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    // 1. 提取带几何坐标的文本框，按空间位置排序并合并断行
    let mut boxes = Vec::new();
    collect_ocr_boxes(&root, &mut boxes);
    let lines = sort_and_merge_boxes(boxes);

    // 2. 过滤提取单词 + 词性 + 中文
    let vocab_list: Vec<ParsedVocabItem> = lines
        .iter()
        .filter_map(|line| parse_ocr_line(line))
        .collect();

    // 3. 逐个打印结果
    if vocab_list.is_empty() {
        println!("该页面没有单词列表");
    } else {
        println!("\n=== 提取到的单词列表（共 {} 个）===", vocab_list.len());
        for (idx, item) in vocab_list.iter().enumerate() {
            let meanings_str: Vec<String> = item
                .entries
                .iter()
                .map(|(pos, cn)| match pos {
                    Some(p) => format!("{} {}", p, cn),
                    None => cn.clone(),
                })
                .collect();
            println!("{}. {} -> {}", idx + 1, item.word, meanings_str.join(" | "));
        }
    }

    Ok(())
}

use crate::vocab_pipeline::submit_vocab_image_path;
use std::sync::mpsc;

/// 异步推理流水线 + 实时进度回调 + 取消令牌测试入口
pub(crate) fn pipeline_async_test(img_path: &str) -> std::io::Result<()> {
    let start = Instant::now();
    let (done_tx, done_rx) = mpsc::channel();

    // 1. 提交真实图片到异步推理队列（主线程非阻塞）
    let (task_id, _cancel_token) = submit_vocab_image_path(
        img_path,
        move |id, stage, progress| {
            println!(
                "[异步进度 #{id}] 阶段: {:?} -> {:.0}% (累计耗时: {:?})",
                stage,
                progress * 100.0,
                start.elapsed()
            );
        },
        move |res| {
            let _ = done_tx.send(res);
        },
    ).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

    println!("主线程已提交任务 #{task_id}，等待后台工作线程完成...");

    // 2. 等待后台 Worker 回调返回强类型解析结果
    let page = done_rx
        .recv_timeout(Duration::from_secs(30))
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "等待推理结果超时"))?
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

    println!(
        "\n=== 异步识别完成（总耗时 {:?}，OCR 内部耗时 {}ms，双栏模式={}，共 {} 个单词）===",
        start.elapsed(),
        page.ocr_elapsed_ms,
        page.is_two_column,
        page.items.len()
    );

    if page.items.is_empty() {
        println!("该页面没有单词列表");
    } else {
        for (idx, item) in page.items.iter().enumerate() {
            let meanings: Vec<String> = item
                .entries
                .iter()
                .map(|(pos, cn)| match pos {
                    Some(p) => format!("{p} {cn}"),
                    None => cn.clone(),
                })
                .collect();
            println!("{}. {} -> {}", idx + 1, item.word, meanings.join(" | "));
        }
    }

    // 3. 验证 CancelToken 中途取消机制
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let (cancel_id, token) = submit_vocab_image_path(
        img_path,

        |id, stage, _| println!("[取消测试 #{id}] 阶段: {:?}", stage),
        move |res| {
            let _ = cancel_tx.send(res);
        },
    )
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

    token.cancel();
    let cancel_res = cancel_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "取消回调超时"))?;

    assert!(cancel_res.is_err(), "任务 #{cancel_id} 触发取消后应返回 Err");
    println!("\n取消令牌验证通过：任务 #{cancel_id} 已成功中断");

    Ok(())
}

#[cfg(test)]
mod pipeline_unit_tests {
    use super::*;

    /// 供 `cargo test` 直接运行的无图片单元测试
    #[test]
    fn test_mock_two_column_vocab_parsing() {
        let mock_json = r#"{
            "elapsed_ms": 42,
            "full_text": "",
            "blocks": [
                {
                    "text": "abandon /ə'bændən/ vt. 放弃；抛弃",
                    "confidence": 0.98,
                    "box_points": [[20.0, 50.0], [380.0, 50.0], [380.0, 80.0], [20.0, 80.0]]
                },
                {
                    "text": "n. 放任，狂热",
                    "confidence": 0.95,
                    "box_points": [[25.0, 85.0], [220.0, 85.0], [220.0, 112.0], [25.0, 112.0]]
                },
                {
                    "text": "absorb vt. 吸收；吸引",
                    "confidence": 0.96,
                    "box_points": [[20.0, 140.0], [360.0, 140.0], [360.0, 170.0], [20.0, 170.0]]
                },
                {
                    "text": "的注意力",
                    "confidence": 0.92,
                    "box_points": [[25.0, 175.0], [180.0, 175.0], [180.0, 200.0], [25.0, 200.0]]
                },
                {
                    "text": "capacity n. 容量；能力",
                    "confidence": 0.97,
                    "box_points": [[450.0, 52.0], [780.0, 52.0], [780.0, 82.0], [450.0, 82.0]]
                },
                {
                    "text": "capture vt. 捕获；占领",
                    "confidence": 0.96,
                    "box_points": [[450.0, 142.0], [790.0, 142.0], [790.0, 172.0], [450.0, 172.0]]
                },
                {
                    "text": "decline vi./vt. 下降；婉拒",
                    "confidence": 0.95,
                    "box_points": [[450.0, 210.0], [795.0, 210.0], [795.0, 240.0], [450.0, 240.0]]
                },
                {
                    "text": "noise_watermark_xyz",
                    "confidence": 0.30,
                    "box_points": [[300.0, 300.0], [400.0, 300.0], [400.0, 320.0], [300.0, 320.0]]
                }
            ]
        }"#;

        let res = crate::vocab_pipeline::parse_ocr_json_to_vocab(mock_json)
            .expect("解析 mock JSON 失败");

        assert!(res.is_two_column, "应自动识别为左右双栏排版");
        assert_eq!(res.items.len(), 5, "低置信度杂点应被过滤，保留 5 个有效词条");
        assert_eq!(res.items[0].word, "abandon");
        assert_eq!(res.items[0].entries.len(), 2);
        assert_eq!(res.items[1].word, "absorb");
        assert_eq!(res.items[1].entries[0].1, "吸收；吸引的注意力");
        assert_eq!(res.items[2].word, "capacity");
        assert_eq!(res.items[4].word, "decline");
    }
}
