// Multi-font Thai copy-fidelity harness.
// Renders a fixed Thai corpus, one page per font, into one PDF.
// Font paths are passed as CLI args; output path is arg[1].
//
//   cargo run --release --example thai_repro -- <out.pdf> <font1.ttf> <font2.ttf> ...
//
// The first line of each page is the font's file stem (ASCII) so the scorer
// can label pages. Extract with the authoritative Preview path and diff each
// Thai line against CORPUS (kept in sync with the scorer).
use krilla::geom::Point;
use krilla::page::PageSettings;
use krilla::text::{Font, TextDirection};
use krilla::Document;
use std::path::PathBuf;

// Hard cases: every mark register, sara am, stacked marks, the book title,
// and the exact words that corrupted in the book TOC.
const CORPUS: &[&str] = &[
    "ให้ลากเส้น DB จากจุด D ตั้งฉากกับ AC",
    "ปิ ปี ปึ ปื ปุ ปู กิจ ผู้ ที่ น้ำ สิ่ง",
    "เก๊ะ ก๋วยเตี๋ยว สิทธิ์ สํานวน มัน ทำให้",
    "ตำราหลักมูลแห่งเรขาคณิต บรรพที่ ๑",
    "โครงสร้าง เรื่อง เชิง พีชคณิต สมัยใหม่",
    "ตำ ทำ นำ คำ ขำ จำ ดำ รำ ลำ สำ",
];

fn stem(path: &str) -> String {
    PathBuf::from(path)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "font".into())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: thai_repro <out.pdf> <font1> [font2 ...]");
        std::process::exit(1);
    }
    let out = &args[1];
    let fonts = &args[2..];

    let mut doc = Document::new();
    for fp in fonts {
        let data = match std::fs::read(PathBuf::from(fp)) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {fp}: {e}");
                continue;
            }
        };
        let f = match Font::new(data.into(), 0) {
            Some(f) => f,
            None => {
                eprintln!("skip {fp}: not a usable font");
                continue;
            }
        };
        let mut page = doc.start_page_with(PageSettings::from_wh(480.0, 220.0).unwrap());
        let mut s = page.surface();
        // label line (ASCII, so it never confounds the Thai diff)
        s.draw_text(
            Point::from_xy(10.0, 22.0),
            f.clone(),
            12.0,
            &format!("FONT:{}", stem(fp)),
            false,
            TextDirection::Auto,
        );
        let mut y = 52.0;
        for line in CORPUS {
            s.draw_text(
                Point::from_xy(10.0, y),
                f.clone(),
                18.0,
                line,
                false,
                TextDirection::Auto,
            );
            y += 28.0;
        }
        s.finish();
        page.finish();
    }
    std::fs::write(out, doc.finish().unwrap()).unwrap();
    eprintln!("wrote {out}");
}
