# Lightroom XMP preset support

HumanPro imports Adobe Camera Raw / Lightroom develop presets stored as .xmp files.

## Supported settings

Exposure, contrast, highlights, shadows, whites, blacks, temperature, tint, texture,
clarity, dehaze, vibrance, saturation, sharpening, luminance noise reduction and
color noise reduction are imported into the non-destructive EditState.

The importer intentionally does not claim full Lightroom rendering compatibility.
Camera profiles, parametric/point curves, HSL color grading, calibration, masks,
lens corrections, crop geometry and process-version-specific rendering are retained
for later implementation. Unsupported XMP fields are ignored rather than guessed.

## Use

Choose Import Lightroom preset (.xmp) in the HumanPro toolbar. The imported
settings populate the Develop panel and remain editable. Import does not alter source
image pixels; the actual pixel renderer will consume the recipe in a subsequent stage.
