//! Import Adobe Lightroom / Camera Raw develop presets from XMP sidecar files.
use crate::EditState;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq)]
pub struct LightroomPreset {
    pub name: String,
    pub uuid: Option<String>,
    pub edits: EditState,
}

#[derive(Debug, Error)]
pub enum PresetImportError {
    #[error("invalid XMP/XML: {0}")]
    Xml(#[from] roxmltree::Error),
    #[error("XMP document does not contain Lightroom develop settings")]
    NotALightroomPreset,
    #[error("invalid numeric value for Lightroom setting {setting}: {value}")]
    InvalidNumber { setting: &'static str, value: String },
}

fn setting<'a>(doc: &'a roxmltree::Document<'a>, name: &str) -> Option<&'a str> {
    doc.descendants().find_map(|node| {
        node.attributes()
            .find(|attribute| attribute.name() == name)
            .map(|attribute| attribute.value())
    })
}

fn number(doc: &roxmltree::Document<'_>, name: &'static str) -> Result<Option<f32>, PresetImportError> {
    let Some(raw) = setting(doc, name) else { return Ok(None); };
    let value = raw.parse::<f32>().map_err(|_| PresetImportError::InvalidNumber {
        setting: name, value: raw.to_owned(),
    })?;
    if !value.is_finite() {
        return Err(PresetImportError::InvalidNumber { setting: name, value: raw.to_owned() });
    }
    Ok(Some(value))
}

fn text(doc: &roxmltree::Document<'_>, name: &str) -> Option<String> {
    doc.descendants()
        .find(|node| node.is_element() && node.tag_name().name() == name)
        .and_then(|node| node.text())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn assign(target: &mut f32, value: Option<f32>) {
    if let Some(value) = value { *target = value; }
}

/// Parses an Adobe XMP preset and maps its develop settings into HumanPro's recipe.
pub fn import_lightroom_xmp(source: &str) -> Result<LightroomPreset, PresetImportError> {
    let doc = roxmltree::Document::parse(source)?;
    let has_settings = ["Exposure2012", "Temperature", "Tint", "Contrast2012",
        "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012",
        "Texture", "Clarity2012", "Dehaze", "Vibrance", "Saturation"]
        .iter().any(|key| setting(&doc, key).is_some());
    if !has_settings { return Err(PresetImportError::NotALightroomPreset); }

    let mut edits = EditState::default();
    assign(&mut edits.exposure_ev, number(&doc, "Exposure2012")?);
    assign(&mut edits.contrast, number(&doc, "Contrast2012")?);
    assign(&mut edits.highlights, number(&doc, "Highlights2012")?);
    assign(&mut edits.shadows, number(&doc, "Shadows2012")?);
    assign(&mut edits.whites, number(&doc, "Whites2012")?);
    assign(&mut edits.blacks, number(&doc, "Blacks2012")?);
    assign(&mut edits.temperature, number(&doc, "Temperature")?);
    assign(&mut edits.tint, number(&doc, "Tint")?);
    assign(&mut edits.texture, number(&doc, "Texture")?);
    assign(&mut edits.clarity, number(&doc, "Clarity2012")?);
    assign(&mut edits.dehaze, number(&doc, "Dehaze")?);
    assign(&mut edits.vibrance, number(&doc, "Vibrance")?);
    assign(&mut edits.saturation, number(&doc, "Saturation")?);
    assign(&mut edits.sharpening, number(&doc, "Sharpness")?);
    assign(&mut edits.noise_reduction, number(&doc, "LuminanceSmoothing")?);
    assign(&mut edits.color_noise_reduction, number(&doc, "ColorNoiseReduction")?);

    let name = text(&doc, "Name")
        .or_else(|| setting(&doc, "Name").map(str::to_owned))
        .unwrap_or_else(|| "Imported Lightroom preset".to_owned());
    let uuid = setting(&doc, "UUID").map(str::to_owned);
    Ok(LightroomPreset { name, uuid, edits })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_lightroom_develop_settings() {
        let xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/" xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"><rdf:RDF><rdf:Description crs:Name="Portrait Warm" crs:UUID="abc" crs:Exposure2012="0.75" crs:Contrast2012="12" crs:Temperature="5600" crs:Tint="8" crs:Texture="-10" crs:Clarity2012="5" crs:Vibrance="20"/></rdf:RDF></x:xmpmeta>"#;
        let preset = import_lightroom_xmp(xmp).unwrap();
        assert_eq!(preset.name, "Portrait Warm");
        assert_eq!(preset.uuid.as_deref(), Some("abc"));
        assert_eq!(preset.edits.exposure_ev, 0.75);
        assert_eq!(preset.edits.temperature, 5600.0);
        assert_eq!(preset.edits.texture, -10.0);
        assert_eq!(preset.edits.vibrance, 20.0);
    }

    #[test]
    fn rejects_non_preset_xml() {
        assert!(matches!(import_lightroom_xmp("<root/>"), Err(PresetImportError::NotALightroomPreset)));
    }

    #[test]
    fn rejects_non_finite_values() {
        let xmp = r#"<rdf:Description xmlns:rdf="urn:rdf" xmlns:crs="urn:crs" crs:Exposure2012="NaN"/>"#;
        assert!(matches!(import_lightroom_xmp(xmp), Err(PresetImportError::InvalidNumber { .. })));
    }
}
