# ADR 0006: Decode common raster formats with explicit orientation and profile metadata
- Status: Accepted
- Date: 2026-12-20

## Decision
Use the Rust image crate for initial JPEG, PNG, TIFF, WebP and BMP decoding/encoding. Decode to a stable RGB8 working buffer for the first stage. Apply EXIF orientation explicitly before exposing pixels, and retain embedded ICC profile bytes in image metadata rather than silently discarding them.

## Consequences
- The document layer receives consistently oriented pixels.
- ICC bytes remain available for the color-management stage; this initial decoder does not claim to perform ICC transforms.
- RAW remains a separate LibRaw-backed path and must preserve camera-specific preview/development behavior from the Python implementation.
- JPEG quality, metadata round-tripping, 16-bit paths and wide-gamut color management require explicit export policy and regression tests before release.
