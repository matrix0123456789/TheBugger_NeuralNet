namespace NeuralNet;

public class Teacher
{
    public int EpochCounter = 0;
    public float lastEpochError = float.NaN;
    public NeuralNetwork network;
    public FloatArrayCollection ExamplesInput;
    public FloatArrayCollection ExamplesOutput;
    public FloatArrayCollection TestDataInput;
    public FloatArrayCollection TestDataOutput;

    public void StartTeaching()
    {
        var thread = new Thread(() =>
        {
            while (true)
            {
                EpochCounter++;
                network.TeachOnce(ExamplesInput, ExamplesOutput, 0.01f);

                var testDataRealOutput = network.Run(TestDataInput);
                lastEpochError=FloatArrayCollection.AverageAbsoluteDiff(testDataRealOutput, TestDataOutput);
            }
        });
        thread.Start();
    }
}