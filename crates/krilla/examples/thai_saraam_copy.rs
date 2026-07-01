// cargo run -p krilla --example thai_saraam_copy --features simple-text
// Repro for: Thai sara-am (U+0E33) copy corruption via shared-glyph / dup-CID ToUnicode.
// Set THAI_FONT to a .ttf/.otf with U+0E33 (e.g. NotoSerifThai-VF.ttf or Kinnari.otf).
//
//   line A:  สา   (so-sua + standalone sara-aa า)
//   line B:  ตำ   (to-tao + sara-am ำ, which shapes to nikhahit + sara-aa)
// The sara-aa GLYPH in line B is the SAME glyph as the standalone า in line A,
// so its single ToUnicode CID entry collides and line B over-copies.

use std::path::PathBuf;
use std::sync::Arc;

use krilla::geom::Point;
use krilla::page::PageSettings;
use krilla::text::{Font, TextDirection};
use krilla::Document;

fn main() {
    let path = std::env::var("THAI_FONT").expect(
        "set THAI_FONT to a .ttf/.otf with Thai (e.g. NotoSerifThai-VF.ttf or Kinnari.otf)",
    );
    let data = std::fs::read(&path).expect("read font");
    let font = Font::new(Arc::new(data).into(), 0).expect("load font");

    let mut document = Document::new();
    let mut page = document.start_page_with(PageSettings::from_wh(420.0, 200.0).unwrap());
    let mut surface = page.surface();

    // A) standalone sara-aa  ส + า
    surface.draw_text(
        Point::from_xy(20.0, 40.0),
        font.clone(),
        28.0,
        "\u{0E2A}\u{0E32}", // สา
        false,
        TextDirection::Auto,
    );
    // B) sara-am             ต + ำ   (ำ -> nikhahit + sara-aa, reuses the า glyph)
    surface.draw_text(
        Point::from_xy(20.0, 90.0),
        font.clone(),
        28.0,
        "\u{0E15}\u{0E33}", // ตำ
        false,
        TextDirection::Auto,
    );

    surface.finish();
    page.finish();
    let pdf = document.finish().unwrap();
    std::fs::write(PathBuf::from("thai_saraam_copy.pdf"), &pdf).unwrap();
    eprintln!("wrote thai_saraam_copy.pdf — open in Apple Preview, Cmd-A Cmd-C, paste.");
}
