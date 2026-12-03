using System.Windows.Documents;

namespace NeuralNet;

public interface ILayer
{
    int InputCount { get; }
    int OutputCount { get; }
    FloatArrayCollection Run(FloatArrayCollection input);
    Wages GetGradients(FloatArrayCollection layerInput, FloatArrayCollection layerDiffs);
    void UpdateByGradient(Wages gradient, float learnigRate);
    FloatArrayCollection GetInputDiffsWaged(FloatArrayCollection? nextLayerDiffs);
}