namespace NeuralNet;

public class FloatArrayCollection
{
    public readonly int ItemsCount;
    public readonly int ItemSize;
    public readonly Memory<float> Raw;

    public FloatArrayCollection(int itemsCount, int itemSize)
    {
        ItemsCount = itemsCount;
        ItemSize = itemSize;
        Raw = new Memory<float>(new float[itemsCount * itemSize]);
    }

    public float this[int itemIndex, int valueIndex]
    {
        get => Raw.Span[itemIndex * ItemSize + valueIndex];
        set => Raw.Span[itemIndex * ItemSize + valueIndex] = value;
    }

    public static FloatArrayCollection operator -(FloatArrayCollection a, FloatArrayCollection b)
    {
        if (a.ItemsCount != b.ItemsCount || a.ItemSize != b.ItemSize)
        {
            throw new ArgumentException("Collections must have the same dimensions for subtraction.");
        }

        var ret = new FloatArrayCollection(a.ItemsCount, a.ItemSize);
        for (var i = 0; i < a.ItemsCount * a.ItemSize; i++)
        {
            ret.Raw.Span[i] = a.Raw.Span[i] - b.Raw.Span[i];
        }

        return ret;
    }

    public void MultiplyByAcctivationFunctionDerriverate(FloatArrayCollection a)
    {
        if (this.ItemsCount != a.ItemsCount || this.ItemSize != a.ItemSize)
        {
            throw new ArgumentException("Collections must have the same dimensions for subtraction.");
        }

        for (var i = 0; i < a.ItemsCount * a.ItemSize; i++)
        {
            this.Raw.Span[i] *= a.Raw.Span[i] * (1 - a.Raw.Span[i]);
        }
    }

    public static float AverageAbsoluteDiff(FloatArrayCollection a, FloatArrayCollection b)
    {
        if (a.ItemsCount != b.ItemsCount || a.ItemSize != b.ItemSize)
        {
            throw new ArgumentException("Collections must have the same dimensions for subtraction.");
        }

        var sum = 0.0f;
        var ret = new FloatArrayCollection(a.ItemsCount, a.ItemSize);
        for (var i = 0; i < a.ItemsCount * a.ItemSize; i++)
        {
            sum += MathF.Abs(a.Raw.Span[i] - b.Raw.Span[i]);
        }

        return sum / (a.ItemsCount * a.ItemSize);
    }
}