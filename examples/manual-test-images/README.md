# Manual upload fixtures

These small fixtures are for checking that the local app accepts JPEG and PNG files, decodes them, and shows its resize behavior. They are **not dermatoscopic lesion images** and must not be used to interpret the classifier's prediction or Grad-CAM map. The app does not detect out-of-distribution inputs and may still return a plausible-looking output.

The JPEG and PNG are two encodings/resolutions of the same generic skin-texture photo; they are not independent samples.

| File | Format | Dimensions | Purpose |
|---|---|---:|---|
| `skin_texture_cc0.jpg` | JPEG | 3693 × 2462 | JPEG upload and non-square resize check |
| `skin_texture_cc0.png` | PNG | 1200 × 800 | PNG upload and non-square resize check |

## Source and license

- Source: [Wikimedia Commons — Image skin texture.jpg](https://commons.wikimedia.org/wiki/File:Image_skin_texture.jpg)
- Original file: [JPEG](https://upload.wikimedia.org/wikipedia/commons/7/75/Image_skin_texture.jpg)
- License: [CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/)
- The Commons file page lists the author as anonymous/unknown and the source as Pixnio. It describes a generic skin texture; it does not identify a lesion, diagnosis, or patient context.
- The PNG is a resized conversion of the JPEG, created locally for format testing. It is not a separate source image.
