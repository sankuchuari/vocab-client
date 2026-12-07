use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::OnceLock;
use vocab_imageprep::{CancelToken, ImageInput, InferenceQueue, ProcessStage, TaskObserver};

/// 过滤 OCR 杂点框的最低置信度阈值
const MIN_OCR_CONFIDENCE: f32 = 0.55;

/// 最终提取出的结构化生词条目（可直接序列化走 TCP/Postcard 协议入库或渲染 UI）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedVocabItem {
    pub word: String,
    pub entries: Vec<(Option<String>, String)>,
}

/// 单页识别完整结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocabPageResult {
    pub ocr_elapsed_ms: u128,
    pub is_two_column: bool,
    pub items: Vec<ParsedVocabItem>,
}

/// 强类型反序列化 `vocab-imageprep` 返回的 JSON（避免 serde_json::Value 动态树开销）
#[derive(Deserialize)]
struct RawOcrResponse {
    elapsed_ms: u128,
    blocks: Vec<RawOcrBlock>,
}

#[derive(Deserialize)]
struct RawOcrBlock {
    text: String,
    confidence: f32,
    box_points: [(f32, f32); 4],
}

#[derive(Debug, Clone)]
struct OcrBox {
    text: String,
    x_min: f32,
    x_max: f32,
    y_center: f32,
    height: f32,
}

/// 异步提交生词本图片识别任务（同时兼容文件路径与内存字节流）
///
/// - `on_progress`: 阶段与百分比回调 `(task_id, stage, progress)`，可直接驱动 UI 进度条
/// - `on_complete`: 最终结果回调，已在后台线程完成 JSON 反序列化、单/双栏重排与词性切分
pub fn submit_vocab_ocr<P, C>(
    input: ImageInput,
    on_progress: P,
    on_complete: C,
) -> Result<(u64, CancelToken), String>
where
    P: FnMut(u64, ProcessStage, f32) + Send + 'static,
    C: FnOnce(Result<VocabPageResult, String>) + Send + 'static,
{
    let observer = VocabPipelineObserver {
        on_progress,
        on_complete: Some(on_complete),
    };

    InferenceQueue::global()
        .submit(input, observer)
        .map_err(|e| e.to_string())
}

/// 便捷方法：提交本地文件路径
pub fn submit_vocab_image_path<P, C>(
    path: impl Into<PathBuf>,
    on_progress: P,
    on_complete: C,
) -> Result<(u64, CancelToken), String>
where
    P: FnMut(u64, ProcessStage, f32) + Send + 'static,
    C: FnOnce(Result<VocabPageResult, String>) + Send + 'static,
{
    submit_vocab_ocr(ImageInput::Path(path.into()), on_progress, on_complete)
}

/// 便捷方法：提交相机/相册字节流
pub fn submit_vocab_image_bytes<P, C>(
    bytes: Vec<u8>,
    on_progress: P,
    on_complete: C,
) -> Result<(u64, CancelToken), String>
where
    P: FnMut(u64, ProcessStage, f32) + Send + 'static,
    C: FnOnce(Result<VocabPageResult, String>) + Send + 'static,
{
    submit_vocab_ocr(ImageInput::Bytes(bytes), on_progress, on_complete)
}

struct VocabPipelineObserver<P, C> {
    on_progress: P,
    on_complete: Option<C>,
}

impl<P, C> TaskObserver for VocabPipelineObserver<P, C>
where
    P: FnMut(u64, ProcessStage, f32) + Send + 'static,
    C: FnOnce(Result<VocabPageResult, String>) + Send + 'static,
{
    fn on_progress(&mut self, task_id: u64, stage: ProcessStage, progress: f32) {
        (self.on_progress)(task_id, stage, progress);
    }

    fn on_finished(&mut self, _task_id: u64, result: anyhow::Result<String>) {
        if let Some(cb) = self.on_complete.take() {
            let parsed = result
                .map_err(|e| e.to_string())
                .and_then(|json| parse_ocr_json_to_vocab(&json));
            cb(parsed);
        }
    }
}

/// 纯 CPU 结构化解析主入口（强类型反序列化 + 置信度过滤 + 单/双栏自适应重排 + 词性切分）
pub fn parse_ocr_json_to_vocab(json: &str) -> Result<VocabPageResult, String> {
    let raw: RawOcrResponse =
        serde_json::from_str(json).map_err(|e| format!("解析 OCR JSON 失败: {e}"))?;

    // 1. 强类型提取几何框并过滤低置信度杂点
    let mut boxes = Vec::with_capacity(raw.blocks.len());
    let mut max_page_x: f32 = 0.0;

    for blk in raw.blocks {
        if blk.confidence < MIN_OCR_CONFIDENCE {
            continue;
        }
        let trimmed = blk.text.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;

        for (x, y) in blk.box_points {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }

        max_page_x = max_page_x.max(x_max);
        boxes.push(OcrBox {
            text: trimmed.to_string(),
            x_min,
            x_max,
            y_center: (y_min + y_max) * 0.5,
            height: (y_max - y_min).max(1.0),
        });
    }

    // 2. 自适应单栏 / 双栏重排并合并断行
    let (is_two_column, merged_lines) = layout_sort_and_merge(boxes, max_page_x);

    // 3. 提取单词、词性与中文释义
    let items: Vec<ParsedVocabItem> = merged_lines
        .iter()
        .filter_map(|line| parse_vocab_line(line))
        .collect();

    Ok(VocabPageResult {
        ocr_elapsed_ms: raw.elapsed_ms,
        is_two_column,
        items,
    })
}

/// 检测页面是否为左右双栏单词表：若为双栏则先读左栏再读右栏，防止左右词条交错
fn layout_sort_and_merge(boxes: Vec<OcrBox>, max_page_x: f32) -> (bool, Vec<String>) {
    if boxes.is_empty() || max_page_x <= 0.0 {
        return (false, Vec::new());
    }

    let split_x = max_page_x * 0.46;
    let ascii_boxes: Vec<&OcrBox> = boxes
        .iter()
        .filter(|b| b.text.chars().any(|c| c.is_ascii_alphabetic()))
        .collect();

    let right_col_count = ascii_boxes.iter().filter(|b| b.x_min >= split_x).count();
    let is_two_column =
        ascii_boxes.len() >= 6 && (right_col_count as f32 / ascii_boxes.len() as f32) >= 0.30;

    if !is_two_column {
        return (false, merge_single_column(boxes));
    }

    let mut left_boxes = Vec::new();
    let mut right_boxes = Vec::new();
    for b in boxes {
        // 使用文本框中心 X 坐标归栏，避免左栏长释义越过中线被误分到右栏
        let x_center = (b.x_min + b.x_max) * 0.5;
        if x_center < max_page_x * 0.50 {
            left_boxes.push(b);
        } else {
            right_boxes.push(b);
        }
    }

    let mut result = merge_single_column(left_boxes);
    result.extend(merge_single_column(right_boxes));
    (true, result)
}

/// 单栏空间排序与纯中文续行合并
fn merge_single_column(mut boxes: Vec<OcrBox>) -> Vec<String> {
    static CN_RE: OnceLock<Regex> = OnceLock::new();
    let cn_re = CN_RE.get_or_init(|| Regex::new(r"[\u{4e00}-\u{9fa5}]").unwrap());

    boxes.sort_by(|a, b| {
        let tol = a.height.min(b.height) * 0.5;
        if (a.y_center - b.y_center).abs() <= tol {
            a.x_min.total_cmp(&b.x_min)
        } else {
            a.y_center.total_cmp(&b.y_center)
        }
    });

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

    for cont in cont_boxes {
        let mut best_idx: Option<usize> = None;
        let mut min_dy = f32::INFINITY;

        for (idx, main) in main_boxes.iter().enumerate() {
            let dy = cont.y_center - main.y_center;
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
            main_boxes[idx].y_center = cont.y_center;
        }
    }

    main_boxes.into_iter().map(|b| b.text).collect()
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

fn parse_vocab_line(raw_line: &str) -> Option<ParsedVocabItem> {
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