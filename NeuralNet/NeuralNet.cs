namespace NeuralNet;

public class NeuralNetwork
{
    public List<ILayer> Layers = new List<ILayer>();
    public FloatArrayCollection Run(FloatArrayCollection input)
    {
        var current = input;
        foreach (var layer in Layers)
        {
            current = layer.Run(current);
        }
        return current;
    }
    
    public Dictionary<ILayer, (FloatArrayCollection,FloatArrayCollection)> RunWithTrace(FloatArrayCollection input)
    {
        var ret = new Dictionary<ILayer, (FloatArrayCollection, FloatArrayCollection)>();
        var current = input;
        foreach (var layer in Layers)
        {
            var layerInput = current;
            var layerOutput = layer.Run(layerInput);
            current = layerOutput;
            ret[layer] = (layerInput, layerOutput);
        }
        return ret;
    }

    public void TeachOnce(FloatArrayCollection examplesInput, FloatArrayCollection examplesOutput, float learnigRate)
    {
        var traces = RunWithTrace(examplesInput);

        var gradients = new Dictionary<ILayer, Wages>();
        FloatArrayCollection? nextLayerDiffs = null;
        for (var layerIndex = this.Layers.Count - 1; layerIndex >= 0; layerIndex--)
        {
            var layer = Layers[layerIndex];
            var (layerInput, layerOutput) = traces[layer];
            var isLastLayer = layerIndex == this.Layers.Count - 1;
            FloatArrayCollection layerDiffs;
            if (isLastLayer)
            {
                layerDiffs = layerOutput - examplesOutput;
            }
            else
            {
                layerDiffs = Layers[layerIndex + 1].GetInputDiffsWaged(nextLayerDiffs);
            }

            layerDiffs.MultiplyByAcctivationFunctionDerriverate(layerOutput);
            gradients[layer] = layer.GetGradients(layerInput, layerDiffs);
            nextLayerDiffs = layerDiffs;
        }

        foreach (var layer in Layers)
        {
            layer.UpdateByGradient(gradients[layer], learnigRate);
        }
    }
}