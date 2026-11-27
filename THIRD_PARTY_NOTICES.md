# Third-party notices

The MIT license in [LICENSE](LICENSE) covers code written by the project team. The items below are not ours and are excluded from it.

## Included in this repository

| File | Origin | License |
|---|---|---|
| `include/kperf.h` | Derived from `kpc_demo.c` by YaoYuan (ibireme), <https://gist.github.com/ibireme/173517c208c7dc333ba962c1f0d67d12>. We received it with the ETH Advanced Systems Lab course material and only added a `_DARWIN_C_SOURCE` define. | Public domain dedication in the file header: "Released into the public domain (unlicense.org)". The gist has no separate LICENSE file. |
| `assets/hero.gif`, `assets/before_after.png`, `assets/social_preview.png` | Built from a photo by Steve Carter, <https://unsplash.com/photos/Ixp4YhCKZkI> (served by picsum.photos as id 1044), converted to grayscale and processed with our AHE code. | [Unsplash License](https://unsplash.com/license) |
| `docs/report.pdf` | Written by the team using the course's IEEE-style report template. | Team work; the template is the course's. |

## Used but not included

| Component | Used for | License |
|---|---|---|
| [ITK](https://itk.org) (Insight Toolkit) | Reference output in `src/itk_verify.cpp` (`make verify`) | Apache 2.0 |
| [Eigen](https://eigen.tuxfamily.org) | Header dependency of ITK | MPL 2.0 |
| [libpng](http://www.libpng.org/pub/png/libpng.html) | Reading and writing PNG images | libpng license |
| Photos from [picsum.photos](https://picsum.photos) | Natural benchmark images, downloaded at run time by `scripts/gen_data.py` | Unsplash License; not redistributed here |
| numpy, matplotlib, Pillow, certifi | Scripts in `scripts/` | BSD-3-Clause, matplotlib license (PSF-based), MIT-CMU (HPND), MPL 2.0 |
