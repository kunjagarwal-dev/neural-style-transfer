# Neural Style Transfer from Scratch (PyTorch + VGG19)

Repaint a photo in the style of a painting by **optimising the pixels** of an image against a pretrained VGG19. I built every part myself: the frozen feature extractor, the Gram matrix, the content, style and total variation losses, and the optimisation loop. It ships as a Streamlit app.

## Results

Four combinations, same settings (style weight 1e4, TV weight 100, 500 steps, 384 px):

![Results grid](outputs/results_grid.png)

Photos are from the [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) dataset. Styles are _The Starry Night_ (Van Gogh) and _The Great Wave off Kanagawa_ (Hokusai), both public domain.

## How it works

Nothing is trained. A single image is optimised.

1. Pass the photo and the painting through a **frozen VGG19**. Deep layers describe _what is in the image_, and shallow layers describe _texture and colour statistics_.
2. Start from a copy of the photo. Repeatedly nudge its pixels (Adam, lr 0.02) to minimise

   `total = content_weight x content_loss + style_weight x style_loss + tv_weight x tv_loss`

| Term         | What it does                                                                                                                                                                                                |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Content loss | MSE between the `conv4_2` features of the result and the photo, which keeps shapes and layout                                                                                                               |
| Style loss   | MSE between **Gram matrices** of `conv1_1`, `conv2_1`, `conv3_1`, `conv4_1`, `conv5_1` (equal weights). A Gram matrix records which channels fire together, with position discarded, so it captures texture |
| TV loss      | Mean absolute difference between neighbouring pixels, which removes high-frequency grain                                                                                                                    |

Implementation details that mattered:

- VGG ReLUs are switched to `inplace=False`, otherwise the stored conv outputs are overwritten.
- The image is clamped to 0..1 after every step, with the in-place `clamp_`.
- The target features and Gram matrices are computed once and detached.
- The ImageNet normalisation lives inside the extractor, so the optimised image stays in plain 0..1.

## Experiments

### Total variation weight (cat + Starry Night, style weight 1e4)

![TV weights](outputs/tv_weight_0.png)

| `tv_weight` | content loss | style loss | TV    | Look                                               |
| ----------- | ------------ | ---------- | ----- | -------------------------------------------------- |
| 0           | 9.61         | 0.0007     | 0.167 | Sharp, busy with fine grain                        |
| 10          | 10.02        | 0.0007     | 0.123 | Slightly cleaner                                   |
| **100**     | 9.72         | 0.0009     | 0.076 | **Grain mostly gone, strokes intact**              |
| 1000        | 12.99        | 0.0015     | 0.047 | Style washed out, background reverts to flat brown |

The photo itself has TV 0.030, so the unregularised result is about 5.5x noisier. I chose 100.

### Style weight

| Cat, style weight | content loss | style loss |
| ----------------- | ------------ | ---------- |
| 1e4               | 10.04        | 0.00068    |
| 1e5               | 30.42        | 0.00020    |

On the cat, 1e5 starts to dissolve the face. On a **busier photo (beagle)** the effect is different:

![Beagle weights](outputs/beagle_weights.png)

For the beagle, 3e4 gave the most visible style with a sharp face, and 1e5 over-smoothed instead of painting more. **The best weight depends on the photo.**

## Limitations

- **Slow:** every image is a separate optimisation (about 20 s for 500 steps at 384 px on an RTX 4050). It is not real time. Fast style transfer would train a network once instead.
- **Colour transfer is approximate.** The results lean grey-blue and don't reproduce the full palette of either painting.
- **One setting doesn't fit every photo** (see the style weight experiment).
- **Image size is capped** by GPU memory (6 GB); I tested 384 px.
- Single seed, qualitative evaluation only. There is no numeric measure of "good style".
- Sample photos carry a small watermark from the dataset.

## Run it

```bash
# install the CUDA build of torch first, then:
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The two style images ship with the repo. VGG19 weights (about 550 MB) download automatically on first run.

## Project structure

```
neural-style-transfer/
├── app.py                 Streamlit app
├── src/
│   ├── vgg.py             frozen VGG19 feature extractor
│   ├── losses.py          content, Gram, style and TV losses
│   ├── style_transfer.py  optimisation loop
│   └── image_utils.py     load, convert and save helpers
├── notebooks/             step-by-step checks (01 to 06)
├── data/style/            the two public-domain paintings
└── outputs/               figures and results
```

## Next steps

- Per-layer style weights and a larger style image for bigger brush strokes
- Fast style transfer (train a feed-forward network on COCO)
