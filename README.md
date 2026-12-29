# digit count

counts how many times each digit from 0 to 9 is drawn in 12 000 pictures

```
[1242, 1537, 958, 1273, 1246, 1289, 1234, 764, 966, 1491]
```

## how it works

1. read a picture, 32x32 in shades of gray
2. move the digit so its center of mass is in the middle, the model was trained on such digits
3. give it to a ready model, [mnist-12](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist) from onnx models
4. the digit with the highest score wins

without step 2 many ones were counted as sevens

the model is right on 98.4% of the 10 000 labeled mnist test digits prepared the same way, so the counts are close but not exact

## run

needs .net 10, unpack [digits.zip](https://www.dropbox.com/s/y9bs6r4nc7pj48c/digits.zip?dl=1) into `data`

```
dotnet run -c Release -p:PublishAot=false digits.cs
```
