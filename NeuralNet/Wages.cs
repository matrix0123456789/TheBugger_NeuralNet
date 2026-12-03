namespace NeuralNet;

public class Wages
{
    public readonly int InputCount;
    public readonly int OutputCount;
    public readonly Memory<float> Raw;

    public Wages(int inputCount, int outputCount)
    {
        InputCount = inputCount;
        OutputCount = outputCount;
        Raw=new Memory<float>(new float[inputCount * outputCount]);
    }

    public float this[int itemIndex, int valueIndex]
    {
        get => Raw.Span[itemIndex * OutputCount + valueIndex];
        set => Raw.Span[itemIndex * OutputCount + valueIndex] = value;
    }

    public void UpdateByGradient(Wages gradient, float learnigRate)
    {
        if(this.InputCount !=gradient.InputCount || this.OutputCount != gradient.OutputCount)
        {
            throw new ArgumentException("Gradient dimensions must match the Wages dimensions.");
        }

        for (var i = 0; i < InputCount * OutputCount; i++)
        {
            this.Raw.Span[i] -= gradient.Raw.Span[i] * learnigRate;
        }
    }

    public void InitRandom()
    {
        var random = new Random();
        for (var i = 0; i < InputCount * OutputCount; i++)
        {
            Raw.Span[i] = (float)(random.NextSingle() * 2 - 1);
        }
    }
}