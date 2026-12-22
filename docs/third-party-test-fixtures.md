# Third-party test fixtures

The Windows RAW decoder smoke test downloads `RAW_KODAK_DC50_é.KDC` from the
`letmaik/rawpy` test suite at pinned commit
`728a5aaee1e01a6e65cbc14885fc0e9d4fc47986`.

The rawpy test-suite notice states that this sample was obtained from
[rawsamples.ch](https://www.rawsamples.ch/) and is licensed under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The sample is downloaded only into the CI runner's temporary directory and is
not copied into this repository or application bundles.

The Windows RAW thumbnail smoke test also downloads `iss030e122639.NEF` from the
same pinned rawpy test-suite commit. It is an ISS photograph from NASA; NASA's
media-use guidance states that NASA-produced imagery is generally not
copyrighted and requests source acknowledgement. The NEF is downloaded only
to the CI runner's temporary directory and is not redistributed.
