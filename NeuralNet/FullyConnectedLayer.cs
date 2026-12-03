namespace NeuralNet;

public class FullyConnectedLayer : ILayer
{
    public int InputCount { get; }
    public int OutputCount { get; }
    private Wages wages;

    public FullyConnectedLayer(int inputCount, int outputCount)
    {
        InputCount = inputCount;
        OutputCount = outputCount;
        wages = new Wages(inputCount, outputCount);
        wages.InitRandom();
    }

    public FloatArrayCollection Run(FloatArrayCollection input)
    {
        var ret = new FloatArrayCollection(input.ItemsCount, OutputCount);
        for (var z = 0; z < input.ItemsCount; z++)
        {
            for (var o = 0; o < OutputCount; o++)
            {
                var sum = 0.0f;
                for (var i = 0; i < InputCount; i++)
                {
                    sum += input[z, i] * wages[i, o];
                }

                var neuronResult = 1.0f / (1.0f + MathF.Exp(-sum));
                ret[z, o] = neuronResult;
            }
        }

        return ret;
    }

    public Wages GetGradients(FloatArrayCollection layerInput, FloatArrayCollection layerDiffs)
    {
        var gradients = new Wages(InputCount, OutputCount);
        for (var o = 0; o < OutputCount; o++)
        {
            for (var z = 0; z < layerInput.ItemsCount; z++)
            {
                for (var i = 0; i < InputCount; i++)
                {
                    gradients[i, o] += layerDiffs[z, o] * layerInput[z, i];
                }
            }
        }

        return gradients;
    }

    public void UpdateByGradient(Wages gradient, float learnigRate)
    {
        wages.UpdateByGradient(gradient, learnigRate);
    }

    public FloatArrayCollection GetInputDiffsWaged(FloatArrayCollection? nextLayerDiffs)
    {
        var ret = new FloatArrayCollection(nextLayerDiffs.ItemsCount, InputCount);
        for (var z = 0; z < nextLayerDiffs.ItemsCount; z++)
        {
            for(var i=0;i<InputCount;i++)
            {
                for(var o=0;o<OutputCount;o++)
                {
                    ret[z, i] += wages[i, o] * nextLayerDiffs[z, o];
                }
            }
        }
        return ret;
    }
}