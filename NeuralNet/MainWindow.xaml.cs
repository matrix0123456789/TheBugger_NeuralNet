using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Navigation;
using System.Windows.Shapes;

namespace NeuralNet;

/// <summary>
/// Interaction logic for MainWindow.xaml
/// </summary>
public partial class MainWindow : Window
{
    private readonly Teacher teacher;

    public MainWindow()
    {
        InitializeComponent();

        var refreshThread = new Thread(() =>
        {
            while (true)
            {
                Thread.Sleep(100);
                Dispatcher.Invoke(() => { RefreshGui(); });
            }
        });
        refreshThread.Start();
        
        var network = new NeuralNetwork()
        {
            Layers = new List<ILayer>()
            {
                new FullyConnectedLayer(2, 128),
                new FullyConnectedLayer(128, 4)
            }
        };

        var inputData = new FloatArrayCollection(1, 2);
        inputData[0, 0] = 0.5f;
        inputData[0, 1] = 0.5f;
        var result = network.Run(inputData);
        var exampleCount = 100;
        var testDataCount = 100;
        this.teacher = new Teacher()
        {
            network = network,
        };
        teacher.ExamplesInput = new FloatArrayCollection(exampleCount, network.Layers.First().InputCount);
        teacher.ExamplesOutput = new FloatArrayCollection(exampleCount, network.Layers.Last().OutputCount);
        for (var i = 0; i < exampleCount; i++)
        {
            var example = GenerateOneExample();
            for (int j = 0; j < example.Item1.Length; j++)
            {
                teacher.ExamplesInput[i, j] = example.Item1[j];
            }
            for (int j = 0; j < example.Item2.Length; j++)
            {
                teacher.ExamplesOutput[i, j] = example.Item2[j];
            }
        }
        teacher.TestDataInput = new FloatArrayCollection(testDataCount, network.Layers.First().InputCount);
        teacher.TestDataOutput = new FloatArrayCollection(testDataCount, network.Layers.Last().OutputCount);
        for (var i = 0; i < testDataCount; i++)
        {
            var example = GenerateOneExample();
            for (int j = 0; j < example.Item1.Length; j++)
            {
                teacher.TestDataInput[i, j] = example.Item1[j];
            }
            for (int j = 0; j < example.Item2.Length; j++)
            {
                teacher.TestDataOutput[i, j] = example.Item2[j];
            }
        }

    }

    private (float[], float[]) GenerateOneExample()
    {
        var randomNumber = Random.Shared.NextSingle();
        return (new float[] { 1.0f,randomNumber }, new float[] { 0.1f,0.2f, randomNumber*0.1f, MathF.Sin(randomNumber) });
    }

    private void RefreshGui()
    {
        LastErrorLabel.Content = teacher.lastEpochError;
        EpochLabel.Content = teacher.EpochCounter;
        try
        {
            var inputData = new FloatArrayCollection(1, teacher.network.Layers.First().InputCount);
            for (var i = 0; i < inputData.ItemSize; i++)
            {
                inputData[0, i] = float.Parse(InputTextBox.Text.Split(' ')[i]);
            }
            var outputData=teacher.network.Run(inputData);
            OutputTextBox.Content = "";
            for(var i=0;i<outputData.ItemSize;i++)
            {
                OutputTextBox.Content += outputData[0, i] + " ";
            }
        }
        catch
        {
            OutputTextBox.Content = "Error";
        }
    }

    private void StartButton_Click(object sender, RoutedEventArgs e)
    {
        teacher.StartTeaching();
    }
}