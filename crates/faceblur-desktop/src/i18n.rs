use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use faceblur_core::EmojiKind;

const EMBEDDED_EN_PO: &str = include_str!("../../../locales/en.po");
const EMBEDDED_ID_PO: &str = include_str!("../../../locales/id.po");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    English,
    Indonesian,
}

impl Language {
    pub fn code(&self) -> &'static str {
        match self {
            Language::English => "en",
            Language::Indonesian => "id",
        }
    }
}

pub struct I18n {
    entries: HashMap<String, String>,
}

impl I18n {
    pub fn load_default() -> Self {
        Self::load(Language::English)
    }

    pub fn load(lang: Language) -> Self {
        let filename = format!("{}.po", lang.code());
        let external = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("locales").join(&filename)))
            .or_else(|| Some(PathBuf::from("locales").join(&filename)));

        if let Some(path) = external
            && path.exists()
            && let Ok(content) = fs::read_to_string(&path)
        {
            return Self::from_po_str(&content);
        }

        let embedded = match lang {
            Language::English => EMBEDDED_EN_PO,
            Language::Indonesian => EMBEDDED_ID_PO,
        };
        Self::from_po_str(embedded)
    }

    pub fn from_po_str(src: &str) -> Self {
        let mut entries = HashMap::new();
        let mut current_id: Option<String> = None;
        let mut current_str: Option<String> = None;
        let mut reading_str = false;

        let flush = |id: &mut Option<String>,
                     val: &mut Option<String>,
                     map: &mut HashMap<String, String>| {
            if let (Some(k), Some(v)) = (id.take(), val.take())
                && !k.is_empty()
                && !v.is_empty()
            {
                map.insert(k, v);
            }
        };

        for raw_line in src.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                flush(&mut current_id, &mut current_str, &mut entries);
                reading_str = false;
                continue;
            }

            if let Some(rest) = line.strip_prefix("msgid ") {
                flush(&mut current_id, &mut current_str, &mut entries);
                current_id = Some(unquote_po(rest));
                current_str = None;
                reading_str = false;
            } else if let Some(rest) = line.strip_prefix("msgstr ") {
                current_str = Some(unquote_po(rest));
                reading_str = true;
            } else if line.starts_with('"') {
                let piece = unquote_po(line);
                if reading_str {
                    if let Some(s) = current_str.as_mut() {
                        s.push_str(&piece);
                    }
                } else if let Some(id) = current_id.as_mut() {
                    id.push_str(&piece);
                }
            }
        }
        flush(&mut current_id, &mut current_str, &mut entries);

        Self { entries }
    }

    pub fn t<'a>(&'a self, key: &'a str) -> &'a str {
        self.entries.get(key).map(String::as_str).unwrap_or(key)
    }

    pub fn fmt(&self, key: &str, vars: &[(&str, &str)]) -> String {
        let mut out = self.t(key).to_string();
        for (k, v) in vars {
            let pat = format!("{{{k}}}");
            out = out.replace(&pat, v);
        }
        out
    }

    pub fn emoji_label(&self, kind: EmojiKind) -> &str {
        match kind {
            EmojiKind::Smile => self.t("emoticon.smile"),
            EmojiKind::Cool => self.t("emoticon.cool"),
            EmojiKind::Laugh => self.t("emoticon.laugh"),
            EmojiKind::HeartEyes => self.t("emoticon.love"),
            EmojiKind::Heart => self.t("emoticon.heart"),
            EmojiKind::Cat => self.t("emoticon.cat"),
            EmojiKind::Star => self.t("emoticon.star"),
        }
    }
}

fn unquote_po(s: &str) -> String {
    let trimmed = s.trim();
    let inner = trimmed
        .strip_prefix('"')
        .and_then(|x| x.strip_suffix('"'))
        .unwrap_or(trimmed);

    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_po_loads_keys() {
        let i18n = I18n::load_default();
        assert_eq!(i18n.t("app.title"), "Studio Gates");
        assert_eq!(i18n.t("emoticon.heart"), "❤️ Heart");
        assert_eq!(
            i18n.fmt("step3.title", &[("count", "5")]),
            "3. Select Faces (5 people)"
        );
    }
}
