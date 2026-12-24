# ABPN RenderSource layer contract

Pinned RapidRAW revision: `2f000f91bd634c4483050b3753e064b8b97a4428`.

## Verified cache boundaries

`RenderSource::identity()` identifies source pixels and dimensions. Keep the derived ABPN result out of this identity; it is not a replacement source image.

`RenderSource::key()` identifies transform, active effects and live-retouch state. `render/gpu/output.rs` checks both source identity and transform key before reusing its rendered source texture and guided coefficients. The ABPN layer revision must therefore contribute to `RenderSource::key()`, alongside both model SHA-256 digests and ABPN parameters. Otherwise changed ABPN settings can reuse a stale pre-processor texture. Do not overload `source.id` or mutate source pixels to force invalidation.

## Layer contract

The source-stage order is geometry warp, working-size downscale, live retouch, depth effects, frame transform, final downscale.

The ABPN RGB result and scalar face alpha must be aligned to the exact `working_size` coordinate space and composited after live retouch, before depth effects and frame transform. Preserve source alpha. Resolve conversion from AP model sRGB output into RapidRAW's working colour space explicitly before writing the blend shader.

The face alpha is a separate scalar channel. When passed through the existing followed-mask route, read the red channel of the RGBA result, not its alpha channel.

## Cache split

Keep inference cache separate from GPU render cache. Its key includes geometry-corrected analysis-source identity, face-analysis `path_hash`, both model SHA-256 digests, and preprocessing/ABPN parameters.

The followed alpha additionally depends on live-retouch key/space. Preview and export may use different working dimensions: retain a canonical inference result and resample RGB layer and alpha independently into each target working size using matching sampling rules.

## Implementation gate

Before a renderer patch, resolve the colour-space conversion against RapidRAW's actual shader conventions, specify layer ownership/lifetime across preview and export, and test no-retouch, clone/heal/liquify, crop/rotation, multiple faces, and preview/export parity. No composite code or runtime claim is made by this contract.
