# Test images

Download [`test100.zip`](https://drive.google.com/file/d/1cMeQeDfYWOSDjux5Fiff235zC0ts1-tU/view?usp=sharing)
(12 MB) into this folder and unzip it here:

```bash
cd data && unzip test100.zip && cd ..      # or extract it with Windows Explorer
```

You then have:

```
data/test100/
  images/      100 grey thermal images, 512 x 512
  masks/       correct gas masks, same names, 0 / 255
  frames.csv   list of the images
```

60 images have gas (`scene_XXXX.png`), 40 have none (`scene_XXXX_noleak.png`, mask all zero). The images are
synthetic, with strong and clearly visible gas: a demo set, not the main test of the model.
