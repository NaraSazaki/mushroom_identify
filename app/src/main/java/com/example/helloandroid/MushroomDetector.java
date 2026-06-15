package com.example.helloandroid;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

public final class MushroomDetector implements AutoCloseable {
    public static final String[] LABELS = {"可食用", "有毒"};
    private static final float SCORE_THRESHOLD = 0.30f;
    private static final float IOU_THRESHOLD = 0.45f;
    private static final int MAX_RESULTS = 20;

    public static final class Detection {
        public final RectF box;
        public final int classIndex;
        public final float score;

        Detection(RectF box, int classIndex, float score) {
            this.box = box;
            this.classIndex = classIndex;
            this.score = score;
        }

        public String label() {
            return LABELS[classIndex];
        }
    }

    private final Interpreter interpreter;
    private final int inputWidth;
    private final int inputHeight;
    private final ByteBuffer inputBuffer;
    private final ByteBuffer outputBuffer;
    private final int[] outputShape;
    private final int[] pixels;
    private final float[] outputValues;
    private final Bitmap inputBitmap;
    private final Canvas inputCanvas;
    private final Paint resizePaint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Rect inputRect;

    public MushroomDetector(Context context) throws IOException {
        Interpreter.Options options = new Interpreter.Options()
                .setNumThreads(Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors())))
                .setUseXNNPACK(true);
        interpreter = new Interpreter(loadModel(context, "mushroom.tflite"), options);

        int[] shape = interpreter.getInputTensor(0).shape();
        if (shape.length != 4 || shape[0] != 1 || shape[3] != 3) {
            throw new IOException("不支援的模型輸入形狀");
        }
        inputHeight = shape[1];
        inputWidth = shape[2];
        if (interpreter.getInputTensor(0).dataType() != DataType.FLOAT32) {
            throw new IOException("模型輸入必須是 FLOAT32");
        }
        inputBuffer = ByteBuffer.allocateDirect(inputWidth * inputHeight * 3 * 4)
                .order(ByteOrder.nativeOrder());
        pixels = new int[inputWidth * inputHeight];

        if (interpreter.getOutputTensorCount() != 1) {
            throw new IOException("模型必須只有一個偵測輸出");
        }
        Tensor outputTensor = interpreter.getOutputTensor(0);
        outputShape = outputTensor.shape();
        if (outputShape.length != 3 || outputTensor.dataType() != DataType.FLOAT32) {
            throw new IOException("不支援的模型輸出格式");
        }
        outputBuffer = ByteBuffer.allocateDirect(outputTensor.numBytes()).order(ByteOrder.nativeOrder());
        outputValues = new float[outputShape[1] * outputShape[2]];
        inputBitmap = Bitmap.createBitmap(inputWidth, inputHeight, Bitmap.Config.ARGB_8888);
        inputCanvas = new Canvas(inputBitmap);
        inputRect = new Rect(0, 0, inputWidth, inputHeight);
    }

    public synchronized List<Detection> detect(Bitmap source) {
        inputCanvas.drawBitmap(source, null, inputRect, resizePaint);
        inputBitmap.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight);
        inputBuffer.rewind();
        for (int pixel : pixels) {
            inputBuffer.putFloat(((pixel >> 16) & 0xff) / 255f);
            inputBuffer.putFloat(((pixel >> 8) & 0xff) / 255f);
            inputBuffer.putFloat((pixel & 0xff) / 255f);
        }
        inputBuffer.rewind();

        outputBuffer.rewind();
        interpreter.run(inputBuffer, outputBuffer);
        outputBuffer.rewind();
        outputBuffer.asFloatBuffer().get(outputValues);
        return parseOutput(outputShape, source.getWidth(), source.getHeight());
    }

    private List<Detection> parseOutput(int[] shape, int sourceWidth, int sourceHeight) {
        int dim1 = shape[1];
        int dim2 = shape[2];
        boolean channelsFirst = dim1 < dim2;
        int channels = channelsFirst ? dim1 : dim2;
        int candidates = channelsFirst ? dim2 : dim1;
        if (channels < 6) {
            return new ArrayList<>();
        }

        List<Detection> candidatesList = new ArrayList<>();
        for (int i = 0; i < candidates; i++) {
            float cx = valueAt(outputValues, channelsFirst, channels, candidates, 0, i);
            float cy = valueAt(outputValues, channelsFirst, channels, candidates, 1, i);
            float width = valueAt(outputValues, channelsFirst, channels, candidates, 2, i);
            float height = valueAt(outputValues, channelsFirst, channels, candidates, 3, i);
            float edible = valueAt(outputValues, channelsFirst, channels, candidates, 4, i);
            float poisonous = valueAt(outputValues, channelsFirst, channels, candidates, 5, i);
            int classIndex = poisonous > edible ? 1 : 0;
            float score = Math.max(edible, poisonous);
            if (score < SCORE_THRESHOLD) {
                continue;
            }

            if (Math.max(Math.max(cx, cy), Math.max(width, height)) <= 2f) {
                cx *= inputWidth;
                cy *= inputHeight;
                width *= inputWidth;
                height *= inputHeight;
            }
            float left = (cx - width / 2f) * sourceWidth / inputWidth;
            float top = (cy - height / 2f) * sourceHeight / inputHeight;
            float right = (cx + width / 2f) * sourceWidth / inputWidth;
            float bottom = (cy + height / 2f) * sourceHeight / inputHeight;
            RectF box = new RectF(
                    clamp(left, 0, sourceWidth), clamp(top, 0, sourceHeight),
                    clamp(right, 0, sourceWidth), clamp(bottom, 0, sourceHeight));
            if (box.width() > 1 && box.height() > 1) {
                candidatesList.add(new Detection(box, classIndex, score));
            }
        }
        return nonMaximumSuppression(candidatesList);
    }

    private static float valueAt(float[] values, boolean channelsFirst, int channels,
                                 int candidates, int channel, int candidate) {
        return channelsFirst
                ? values[channel * candidates + candidate]
                : values[candidate * channels + channel];
    }

    private static List<Detection> nonMaximumSuppression(List<Detection> input) {
        input.sort(Comparator.comparingDouble((Detection d) -> d.score).reversed());
        List<Detection> selected = new ArrayList<>();
        for (Detection detection : input) {
            boolean keep = true;
            for (Detection existing : selected) {
                if (detection.classIndex == existing.classIndex
                        && intersectionOverUnion(detection.box, existing.box) > IOU_THRESHOLD) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                selected.add(detection);
                if (selected.size() == MAX_RESULTS) {
                    break;
                }
            }
        }
        return selected;
    }

    private static float intersectionOverUnion(RectF a, RectF b) {
        float intersection = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left))
                * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
        float union = a.width() * a.height() + b.width() * b.height() - intersection;
        return union <= 0 ? 0 : intersection / union;
    }

    private static float clamp(float value, float min, float max) {
        return Math.max(min, Math.min(max, value));
    }

    private static MappedByteBuffer loadModel(Context context, String assetName) throws IOException {
        try (AssetFileDescriptor descriptor = context.getAssets().openFd(assetName);
             FileInputStream stream = new FileInputStream(descriptor.getFileDescriptor())) {
            return stream.getChannel().map(FileChannel.MapMode.READ_ONLY,
                    descriptor.getStartOffset(), descriptor.getDeclaredLength());
        }
    }

    @Override
    public void close() {
        interpreter.close();
        inputBitmap.recycle();
    }
}
