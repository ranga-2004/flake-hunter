# Tests

These run without a microscope or a screen. From the main folder:

```
py tests/test_saved_wafer.py      scan, bookmark, save, close; reopen with the wafer turned; drive to every bookmark
py tests/test_round_wafer.py       scan a whole round wafer, put it back turned, find it, drive to its flakes
py tests/test_finder_photos.py    find turned, blurred and dusty views of real graphene photos; reject a different wafer
py tests/test_shapes.py            measure flakes of known size and shape: area, straight edges, parallel edges, rectangles
py tests/test_particles.py        count particles whose number, place and size are known; check the 95 % range
```

`test_saved_wafer.py` uses the simulated microscope from Demo mode. `test_finder_photos.py` needs the example
photos that come with [2DMatGMM](https://github.com/Jaluus/2DMatGMM), unzipped next to this folder. The photos are
turned by the computer, so this isn't the same as a wafer that was really taken out and put back.
