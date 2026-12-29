#:package Microsoft.ML.OnnxRuntime@1.23.2
#:package StbImageSharp@2.30.15

using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using StbImageSharp;

// counts how many times each digit is drawn in the pictures

const int ModelSize = 28;
const int NoiseLevel = 40;

using var model = new InferenceSession("mnist-12.onnx");
var counts = new int[10];

foreach (var path in Directory.GetFiles("data/digits", "*.jpg"))
{
    var picture = ImageResult.FromMemory(File.ReadAllBytes(path), ColorComponents.Grey);
    var digit = Recognize(model, PlaceInCenter(picture));
    counts[digit]++;
}

Console.WriteLine($"[{string.Join(", ", counts)}]");

// the model was trained on digits with the center of mass in the middle
static DenseTensor<float> PlaceInCenter(ImageResult picture)
{
    var (centerX, centerY) = FindCenterOfMass(picture);
    var left = (int)Math.Round(centerX - (ModelSize - 1) / 2.0);
    var top = (int)Math.Round(centerY - (ModelSize - 1) / 2.0);
    var input = new DenseTensor<float>([1, 1, ModelSize, ModelSize]);
    for (var y = 0; y < ModelSize; y++)
    {
        for (var x = 0; x < ModelSize; x++)
        {
            input[0, 0, y, x] = GetBrightness(picture, x + left, y + top);
        }
    }
    return input;
}

static (double X, double Y) FindCenterOfMass(ImageResult picture)
{
    double total = 0;
    double sumX = 0;
    double sumY = 0;
    for (var y = 0; y < picture.Height; y++)
    {
        for (var x = 0; x < picture.Width; x++)
        {
            var brightness = GetBrightness(picture, x, y);
            if (brightness >= NoiseLevel)
            {
                total += brightness;
                sumX += x * brightness;
                sumY += y * brightness;
            }
        }
    }
    return (sumX / total, sumY / total);
}

// everything outside the picture is black
static float GetBrightness(ImageResult picture, int x, int y)
{
    if (x < 0 || y < 0 || x >= picture.Width || y >= picture.Height)
    {
        return 0;
    }
    return picture.Data[y * picture.Width + x];
}

// the model gives a score for each digit, the highest one wins
static int Recognize(InferenceSession model, DenseTensor<float> input)
{
    var inputs = new[] { NamedOnnxValue.CreateFromTensor(model.InputNames[0], input) };
    using var results = model.Run(inputs);
    var scores = results[0].AsEnumerable<float>().ToArray();
    return Array.IndexOf(scores, scores.Max());
}
