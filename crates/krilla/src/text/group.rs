use std::cell::{RefCell, RefMut};
use std::ops::Range;
use std::rc::Rc;

use skrifa::MetadataProvider;

use crate::color::rgb;
use crate::text::type3::ColoredGlyph;
use crate::text::Glyph;
use crate::text::{FontContainer, FontIdentifier};

pub(crate) enum GlyphSpan<'a, T>
where
    T: Glyph,
{
    Unspanned(&'a [T]),
    Spanned(&'a [T], &'a str),
}

impl<T> GlyphSpan<'_, T>
where
    T: Glyph,
{
    pub(crate) fn glyphs(&self) -> &[T] {
        match self {
            GlyphSpan::Unspanned(glyphs) => glyphs,
            GlyphSpan::Spanned(glyphs, _) => glyphs,
        }
    }

    pub(crate) fn actual_text(&self) -> Option<&str> {
        match self {
            GlyphSpan::Unspanned(_) => None,
            GlyphSpan::Spanned(_, text) => Some(text),
        }
    }
}

/// In PDF, correspondences between glyphs and Unicode codepoints are expressed
/// via a CMAP. In a CMAP, you can assign a sequence of Unicode codepoints to each
/// glyph. There are two issues with this approach:
/// - How to deal with the fact that the same glyph might be assigned two different codepoints
///   in different contexts (i.e. space and NZWJ).
/// - How to deal with complex shaping scenarios, where there is not a one-to-one or
///   one-to-many correspondence between glyphs and codepoints, but instead a many-to-one
///   or many-to-many mapping.
///
/// The answer to this is the `ActualText` feature of PDF, which allows to define some custom
/// actual text for a number of glyphs, which overrides anything else. Unfortunately, this
/// is seemingly only supported in Acrobat and Chrome, but it's the only proper way of addressing
/// this issue.
///
/// This is the task of the `TextSpanner`. Given a sequence of glyphs, it segments the
/// sequence into subruns of glyphs that either do need to be wrapped in an actual text
/// attribute, or not.
pub(crate) struct GlyphSpanner<'a, T>
where
    T: Glyph,
{
    slice: &'a [T],
    context_color: rgb::Color,
    reversed: bool,
    forbid_invalid_codepoints: bool,
    font_container: Rc<RefCell<FontContainer>>,
    text: &'a str,
}

impl<'a, T> GlyphSpanner<'a, T>
where
    T: Glyph,
{
    pub(crate) fn new(
        slice: &'a [T],
        text: &'a str,
        reversed: bool,
        forbid_invalid_codepoints: bool,
        context_color: rgb::Color,
        font_container: Rc<RefCell<FontContainer>>,
    ) -> Self {
        Self {
            slice,
            context_color,
            reversed,
            forbid_invalid_codepoints,
            text,
            font_container,
        }
    }
}

impl<'a, T> Iterator for GlyphSpanner<'a, T>
where
    T: Glyph,
{
    type Item = GlyphSpan<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        fn func<U>(
            g: &U,
            context_color: rgb::Color,
            previous_range: Option<Range<usize>>,
            forbid_invalid_codepoints: bool,
            mut font_container: RefMut<FontContainer>,
            text: &str,
        ) -> (Range<usize>, bool)
        where
            U: Glyph,
        {
            let (identifier, pdf_glyph) =
                font_container.add_glyph(ColoredGlyph::new(g.glyph_id(), context_color));
            let pdf_font = font_container
                .get_from_identifier_mut(identifier.clone())
                .unwrap();

            let range = g.text_range().clone();
            let text = &text[range.clone()];
            let codepoints = pdf_font.get_codepoints(pdf_glyph);
            // Check if the glyph has already been assigned codepoints that don't match the
            // one we are seeing right now.
            let incompatible_codepoint = codepoints.is_some_and(|c| c != text);

            // Only set the codepoint if there isn't a previous, different mapping.
            //
            // If we could set it, we only want to insert a codepoint if we are not already
            // building a spanned run (which is the case if the previous range is the same).
            // If we are building a spanned run, it means that the glyphs are part of the same
            // cluster, in which case only the first glyph should be assigned the codepoint,
            // while all other glyphs in the same cluster should not be assigned anything.
            // Otherwise, when copying text from the PDF, we will get the same codepoint multiple
            // times in viewers that don't support `ActualText`.
            //
            // However, in case we are for example exporting to PDF/UA, every glyph is required
            // to have a valid codepoint mapping. So in this case, we still add the codepoints
            // to each glyph in the cluster, this will result in worse copy-pasting in viewers
            // that don't support `ActualText`.
            if !incompatible_codepoint
                && (previous_range != Some(range.clone()) || forbid_invalid_codepoints)
                && codepoints != Some(text)
            {
                pdf_font.set_codepoints(pdf_glyph, text.to_string(), g.location());
            }

            (range, incompatible_codepoint)
        }

        let mut use_span = None;
        let mut count = 1;

        let mut iter = self.slice.iter();

        // Get the range of the first glyph, as well as whether it's
        // incompatible.
        let (first_range, first_incompatible) = func(
            iter.next()?,
            self.context_color,
            None,
            self.forbid_invalid_codepoints,
            self.font_container.borrow_mut(),
            self.text,
        );

        let mut prev_range = first_range.clone();

        for next in iter {
            let (next_range, next_incompatible) = func(
                next,
                self.context_color,
                Some(prev_range.clone()),
                self.forbid_invalid_codepoints,
                self.font_container.borrow_mut(),
                self.text,
            );

            match use_span {
                // In this case, we just started and we are looking at the first two glyphs.
                // This decides whether the current run will be spanned, or not.
                None => {
                    if prev_range == next_range {
                        // The two glyphs are in the same range, so we definitely want this run
                        // to be spanned, and also want to include both glyphs in that run.
                        use_span = Some(true);
                    } else {
                        // Else, whether we use a span depends on whether the first glyph
                        // is incompatible.
                        use_span = Some(first_incompatible);

                        // If either the first glyph or the second glyph are incompatible, they
                        // need to be in separate runs, since they are not part of the same cluster.
                        if first_incompatible || next_incompatible {
                            break;
                        }

                        // If none are incompatible, then `use_span` is false, and we can also
                        // include the next glyph in that unspanned run.
                    }
                }
                // We are currently building a spanned range, and all glyphs
                // are part of the same cluster.
                Some(true) => {
                    // If the next glyph is not part of the same cluster, terminate the current
                    // span and don't include the next one.
                    if prev_range != next_range {
                        break;
                    }
                }
                // We are currently building an unspanned range, meaning the
                // glyphs are not part of the same cluster.
                Some(false) => {
                    // If the previous and next glyph are part of the same range this means
                    // that they are part of the same cluster. This means that the previous
                    // AND the next glyph should be part of the upcoming spanned range, not
                    // the current one. To exclude the next glyph, we need to do
                    // `count -= 1` before terminating.
                    if prev_range == next_range {
                        count -= 1;
                        break;
                    }

                    // If the next one is incompatible, terminate the
                    // current run, since the next one needs to be spanned.
                    if next_incompatible {
                        break;
                    }
                }
            }

            prev_range = next_range;
            count += 1;

            // PDF 1.7 § 14.8.2.3.3 says that `/ReversedChars` show strings shall not contain
            // interior space glyphs. Thus, we check whether we have a glyph that is not the first
            // one and which has a space as its text mapping, and if so, stop after it. That a space
            // is in the same cluster as another codepoint should be exceedingly rare, so we do a
            // literal comparison against `" "` instead of a containment check and prefer to
            // continue otherwise.
            if self.reversed && count > 1 && &self.text[prev_range.clone()] == " " {
                break;
            }
        }

        // If we only had one glyph to begin with (and never entered the for loop), then
        // it should be spanned if its codepoint is incompatible.
        if count == 1 {
            use_span = Some(first_incompatible);
        }

        let (head, tail) = self.slice.split_at(count);
        self.slice = tail;

        let spanned = use_span.unwrap_or(false);

        // A spanned run is a single cluster whose glyphs share one text range.
        // `func` assigns the whole cluster's text to the first glyph that can carry
        // it and nothing to the rest, relying on `/ActualText`. Viewers that ignore
        // inline `/ActualText` (Apple Preview/PDFKit, Firefox) then drop the marks
        // (e.g. Thai `จุด` copies as `จด`). Give every glyph that still has no
        // codepoint its share of the cluster's characters — those not already
        // covered by a sibling glyph — so the ToUnicode CMap alone round-trips.
        let distributed = spanned
            && distribute_cluster_codepoints(
                head,
                &self.text[first_range.clone()],
                self.context_color,
                &mut self.font_container.borrow_mut(),
            );

        // When the cluster was distributed, the ToUnicode CMap round-trips it in glyph
        // order on its own, so the `/ActualText` span is redundant — emit the run
        // Unspanned so that viewers honoring `/ActualText` (Acrobat, Chrome) do not insert
        // a spurious space after each span. We keep the span when codepoints are forced for
        // every glyph (PDF/UA, where the span is still expected) and for clusters we could
        // not distribute: a shared-glyph precomposed character such as Thai sara-am (handled
        // downstream by `ContentBuilder::try_emit_aliased_cluster`) or a true ligature.
        let keep_actual_text = spanned && !(distributed && !self.forbid_invalid_codepoints);

        let fragment = if keep_actual_text {
            GlyphSpan::Spanned(head, &self.text[first_range])
        } else {
            GlyphSpan::Unspanned(head)
        };

        Some(fragment)
    }
}

/// Give each glyph in a spanned cluster that still lacks a ToUnicode codepoint its
/// share of the cluster's characters. `func` maps the whole cluster text to the first
/// glyph that can carry it, or — when that glyph was already mapped to a shorter string
/// in another context (e.g. base `จ` reused in the cluster `จุ`) — to nothing, leaving
/// the marks unmapped and recoverable only via `/ActualText`. We fill those gaps from
/// the characters not already covered by a sibling glyph, so the ToUnicode CMap alone
/// round-trips in viewers that ignore inline `/ActualText`.
///
/// Returns whether it distributed — i.e. every glyph now carries its own codepoint and
/// the ToUnicode CMap round-trips the cluster in glyph order on its own. The caller uses
/// that to drop the now-redundant `/ActualText` span.
fn distribute_cluster_codepoints<U>(
    head: &[U],
    cluster_text: &str,
    context_color: rgb::Color,
    font_container: &mut FontContainer,
) -> bool
where
    U: Glyph,
{
    let chars: Vec<char> = cluster_text.chars().collect();

    // Act on the 1:1 case: as many glyphs as characters. Then each glyph can carry
    // exactly its own character instead of the first glyph carrying the whole cluster
    // and the rest nothing. This keeps a mark glyph that is shared across clusters
    // (e.g. `◌ั` in both `กั` and `ตั้`) consistent, so the cluster round-trips through
    // ToUnicode alone without dropping or doubling a mark.
    //
    // Other counts (ligatures, one codepoint shaped to several glyphs) keep `func`'s
    // first-glyph-carries-all behavior plus `/ActualText`, which already extracts
    // correctly there.
    if head.len() != chars.len() {
        return false;
    }

    // Shared-glyph safety guard. Per-glyph ToUnicode is correct only when each glyph is a
    // safe carrier for its character. A glyph is safe if either (a) it is char[i]'s own
    // nominal cmap glyph, or (b) it is no codepoint's nominal glyph at all (a pure GSUB
    // variant, e.g. a contextual Thai tone-mark form — it has no standalone identity, so
    // assigning it char[i] cannot collide). It is UNSAFE when it is the nominal glyph of a
    // *different* codepoint: that glyph's CID is shared with a standalone character, so
    // assigning char[i] collides with that character's ToUnicode (one CID, last write wins).
    // Unsafe clusters bail to `func`'s first-glyph-carries-all mapping plus `/ActualText`,
    // which extracts them correctly. This covers reordering matras (Devanagari `कि`, matra
    // glyph is nominal for U+093F), two-part vowels (`ो` reuses the aa-matra glyph `ा`
    // U+093E), and conjunct/medial forms that reuse standalone glyphs (Kannada, Myanmar);
    // Thai stacking marks pass via (a)/(b) and keep copying in viewers that ignore
    // `/ActualText`.
    // Internal collision: two glyphs sharing a glyph id map to one CID, so they cannot carry
    // distinct codepoints (last write wins) and a character is dropped (e.g. the repeated
    // consonant in a Kannada conjunct). Bail to first-glyph-carries-all + `/ActualText`.
    for (i, g) in head.iter().enumerate() {
        if head[..i].iter().any(|h| h.glyph_id() == g.glyph_id()) {
            return false;
        }
    }

    let font = font_container.cid_font().font();
    let charmap = font.font_ref().charmap();
    let mut nominal_gids: Option<std::collections::HashSet<u32>> = None;
    for (g, c) in head.iter().zip(chars.iter().copied()) {
        let gid = g.glyph_id().to_skrifa();
        if charmap.map(c) == Some(gid) {
            continue; // (a) glyph is this character's own nominal glyph
        }
        let set = nominal_gids
            .get_or_insert_with(|| charmap.mappings().map(|(_, g)| g.to_u32()).collect());
        if set.contains(&gid.to_u32()) {
            return false; // shared with a different codepoint's standalone glyph
        }
        // else (b) no codepoint's nominal glyph -> safe pure variant
    }

    for (g, c) in head.iter().zip(chars) {
        let (identifier, pdf_glyph) =
            font_container.add_glyph(ColoredGlyph::new(g.glyph_id(), context_color));
        let pdf_font = font_container.get_from_identifier_mut(identifier).unwrap();
        pdf_font.set_codepoints(pdf_glyph, c.to_string(), g.location());
    }

    true
}

pub(crate) struct GlyphGroup<'a, T>
where
    T: Glyph,
{
    pub(crate) font_identifier: FontIdentifier,
    pub(crate) glyphs: &'a [T],
    // This will be stored in normalized form (i.e. at a font size of 1).
    pub(crate) y_offset: f32,
    // This will be stored in normalized form (i.e. at a font size of 1).
    pub(crate) y_advance: f32,
}

impl<'a, T> GlyphGroup<'a, T>
where
    T: Glyph,
{
    pub fn from_props(glyphs: &'a [T], props: GlyphProps) -> Self {
        GlyphGroup {
            font_identifier: props.font_identifier,
            glyphs,
            y_offset: props.y_offset,
            y_advance: props.y_advance,
        }
    }
}

// The GlyphGrouper further segments glyph runs (that already have been segmented
// by `TextSpanner` into subruns that can be encoded as one consecutive run in PDF.
// This is necessary because:
// - The user provides a font for the whole glyph run, but in PDF, the font might
// have to be switched if the glyph maps to a different Type3 font.
// - The glyph contains a y_offset/y_advance, which cannot be expressed as an adjustment
// and requires us to start a new run with a transformation matrix that takes this
// adjustment into account.
pub(crate) struct GlyphGrouper<'a, T>
where
    T: Glyph,
{
    font_container: Rc<RefCell<FontContainer>>,
    context_color: rgb::Color,
    slice: &'a [T],
}

impl<'a, T> GlyphGrouper<'a, T>
where
    T: Glyph,
{
    pub fn new(
        font_container: Rc<RefCell<FontContainer>>,
        context_color: rgb::Color,
        slice: &'a [T],
    ) -> Self {
        Self {
            font_container,
            context_color,
            slice,
        }
    }
}

impl<'a, T> Iterator for GlyphGrouper<'a, T>
where
    T: Glyph,
{
    type Item = GlyphGroup<'a, T>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        // Guarantees: All glyphs in `head` have the font identifier that is given in
        // `props`, the same size and the same y offset.
        let (head, tail, props) = {
            let mut count = 1;

            let mut iter = self.slice.iter();
            let first = get_glyph_props(
                iter.next()?,
                self.context_color,
                &mut self.font_container.borrow_mut(),
            );

            for next in iter {
                let temp_glyph = get_glyph_props(
                    next,
                    self.context_color,
                    &mut self.font_container.borrow_mut(),
                );

                // If either of those is different, we need to start a new subrun.
                if first.font_identifier != temp_glyph.font_identifier
                    || first.y_offset != temp_glyph.y_offset
                    || first.y_advance != 0.0
                    || temp_glyph.y_advance != 0.0
                {
                    break;
                }

                count += 1;
            }

            let (head, tail) = self.slice.split_at(count);
            (head, tail, first)
        };

        self.slice = tail;

        let glyph_group = GlyphGroup::from_props(head, props);

        Some(glyph_group)
    }
}

pub(crate) struct GlyphProps {
    font_identifier: FontIdentifier,
    y_offset: f32,
    y_advance: f32,
}

pub(crate) fn get_glyph_props<U>(
    g: &U,
    context_color: rgb::Color,
    font_container: &mut FontContainer,
) -> GlyphProps
where
    U: Glyph,
{
    // Safe because we've already added all glyphs in the text spanner.
    let font_identifier = font_container
        .font_identifier(ColoredGlyph::new(g.glyph_id(), context_color))
        .unwrap();

    GlyphProps {
        font_identifier,
        y_offset: g.y_offset(1.0),
        y_advance: g.y_advance(1.0),
    }
}

pub fn use_text_spanner(
    glyphs: &[impl Glyph],
    text: &str,
    context_color: rgb::Color,
    font_container: &mut FontContainer,
) -> bool {
    if glyphs.is_empty() {
        return false;
    }

    let mut do_text_span = false;
    // We _might_ need to group glyphs either if they are mapped to different PDF fonts (which
    // can only happen for Type3 fonts, not CID fonts), or if a glyph has a different y/x offset.
    // Note that it's of course possible that we always use the same Type3 font, but we need to
    // be conservative here.

    let mut check_single = |glyph, do_text_span: &mut bool| {
        // As soon as we know that the glyph run requires a text span, we do not insert any codepoints
        // anymore, because otherwise we might unnecessarily pollute the cmap with entries that
        // wouldn't be necessary. The text spanner will then iterate over the all glyphs again
        // and thus take care of inserting cmap entries for any remaining glyphs we ignore now.
        // The only reason we keep going and don't early abort is in order to fully
        // check the `do_glyph_grouping` property.
        if !*do_text_span {
            check_text_span_prop(glyph, text, context_color, font_container, do_text_span);
        }
    };

    for glyphs in glyphs.windows(2) {
        let prev = &glyphs[0];
        let next = &glyphs[1];

        // If two glyphs are part of the same cluster, we definitely need a text span.
        do_text_span |= prev.text_range() == next.text_range();

        check_single(prev, &mut do_text_span);
    }

    // Since windows checks groups of two, we need to manually check the last glyph
    check_single(glyphs.last().unwrap(), &mut do_text_span);

    do_text_span
}

fn check_text_span_prop(
    glyph: &impl Glyph,
    text: &str,
    context_color: rgb::Color,
    font_container: &mut FontContainer,
    do_text_span: &mut bool,
) {
    let (identifier, pdf_glyph) =
        font_container.add_glyph(ColoredGlyph::new(glyph.glyph_id(), context_color));
    let pdf_font = font_container
        .get_from_identifier_mut(identifier.clone())
        .unwrap();

    let range = glyph.text_range().clone();
    let text = &text[range.clone()];
    let codepoints = pdf_font.get_codepoints(pdf_glyph);

    if codepoints.is_some_and(|t| t != text) {
        // If there already exists an entry, then the codepoints are invalid, and we will have to
        // use a text span.
        *do_text_span = true;
    } else if codepoints.is_none() {
        pdf_font.set_codepoints(pdf_glyph, text.to_string(), glyph.location());
    }
}
