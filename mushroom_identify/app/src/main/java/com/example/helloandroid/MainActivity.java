package com.example.helloandroid;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageDecoder;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;
import android.view.View;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public final class MainActivity extends AppCompatActivity {
    private static final String TAG = "MushroomApp";

    private final ExecutorService inferenceExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean processing = new AtomicBoolean(false);
    private MushroomDetector detector;
    private ProcessCameraProvider cameraProvider;
    private long previousFrameTime;
    private float smoothedFps;
    private final CameraFrameConverter frameConverter = new CameraFrameConverter();

    private LinearLayout menuPanel;
    private FrameLayout detectionContainer;
    private PreviewView previewView;
    private ImageView selectedImage;
    private DetectionOverlay overlay;
    private TextView statusText;
    private Button anotherImageButton;

    private final ActivityResultLauncher<String> cameraPermissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), granted -> {
                if (granted) {
                    startCamera();
                } else {
                    Toast.makeText(this, "相機權限遭拒，仍可使用圖片辨識。", Toast.LENGTH_LONG).show();
                    showMenu();
                }
            });

    private final ActivityResultLauncher<String[]> imagePicker =
            registerForActivityResult(new ActivityResultContracts.OpenDocument(), uri -> {
                if (uri == null) {
                    showMenu();
                    return;
                }
                openSelectedImage(uri);
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        menuPanel = findViewById(R.id.menuPanel);
        detectionContainer = findViewById(R.id.detectionContainer);
        previewView = findViewById(R.id.previewView);
        selectedImage = findViewById(R.id.selectedImage);
        overlay = findViewById(R.id.detectionOverlay);
        statusText = findViewById(R.id.statusText);
        anotherImageButton = findViewById(R.id.anotherImageButton);

        try {
            detector = new MushroomDetector(this);
        } catch (Exception error) {
            Log.e(TAG, "Unable to load model", error);
            Toast.makeText(this, R.string.model_missing, Toast.LENGTH_LONG).show();
        }

        findViewById(R.id.cameraButton).setOnClickListener(view -> enterCameraMode());
        findViewById(R.id.imageButton).setOnClickListener(view -> chooseImage());
        findViewById(R.id.backButton).setOnClickListener(view -> showMenu());
        anotherImageButton.setOnClickListener(view -> chooseImage());
    }

    private boolean ensureModel() {
        if (detector != null) {
            return true;
        }
        Toast.makeText(this, R.string.model_missing, Toast.LENGTH_LONG).show();
        return false;
    }

    private void enterCameraMode() {
        if (!ensureModel()) {
            return;
        }
        showDetectionScreen(true);
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA);
        }
    }

    private void chooseImage() {
        if (!ensureModel()) {
            return;
        }
        stopCamera();
        imagePicker.launch(new String[]{"image/*"});
    }

    private void showDetectionScreen(boolean cameraMode) {
        menuPanel.setVisibility(View.GONE);
        detectionContainer.setVisibility(View.VISIBLE);
        previewView.setVisibility(cameraMode ? View.VISIBLE : View.GONE);
        selectedImage.setVisibility(cameraMode ? View.GONE : View.VISIBLE);
        anotherImageButton.setVisibility(cameraMode ? View.GONE : View.VISIBLE);
        statusText.setText(R.string.waiting);
        overlay.clear();
    }

    private void showMenu() {
        stopCamera();
        processing.set(false);
        overlay.clear();
        selectedImage.setImageDrawable(null);
        detectionContainer.setVisibility(View.GONE);
        menuPanel.setVisibility(View.VISIBLE);
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            try {
                cameraProvider = future.get();
                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                ImageAnalysis analysis = new ImageAnalysis.Builder()
                        .setTargetResolution(new Size(640, 480))
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build();
                analysis.setAnalyzer(inferenceExecutor, this::analyzeFrame);

                CameraSelector preferred = isEmulator()
                        ? CameraSelector.DEFAULT_FRONT_CAMERA : CameraSelector.DEFAULT_BACK_CAMERA;
                CameraSelector fallback = isEmulator()
                        ? CameraSelector.DEFAULT_BACK_CAMERA : CameraSelector.DEFAULT_FRONT_CAMERA;
                CameraSelector selector = cameraProvider.hasCamera(preferred) ? preferred : fallback;
                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(this, selector, preview, analysis);
                previousFrameTime = 0;
                smoothedFps = 0;
            } catch (Exception error) {
                Log.e(TAG, "Unable to start camera", error);
                Toast.makeText(this, "模擬器相機無法啟動，請檢查 AVD 相機設定。", Toast.LENGTH_LONG).show();
                showMenu();
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void analyzeFrame(ImageProxy image) {
        if (!processing.compareAndSet(false, true)) {
            image.close();
            return;
        }
        try {
            Bitmap bitmap = frameConverter.convert(image);
            List<MushroomDetector.Detection> results = detector.detect(bitmap);
            int sourceWidth = bitmap.getWidth();
            int sourceHeight = bitmap.getHeight();
            long now = SystemClock.elapsedRealtime();
            if (previousFrameTime != 0) {
                float currentFps = 1000f / Math.max(1, now - previousFrameTime);
                smoothedFps = smoothedFps == 0 ? currentFps : smoothedFps * 0.8f + currentFps * 0.2f;
            }
            previousFrameTime = now;
            runOnUiThread(() -> showResults(results, sourceWidth,
                    sourceHeight, true, smoothedFps));
        } catch (Exception error) {
            Log.e(TAG, "Frame inference failed", error);
        } finally {
            image.close();
            processing.set(false);
        }
    }

    private void openSelectedImage(Uri uri) {
        showDetectionScreen(false);
        statusText.setText(R.string.waiting);
        inferenceExecutor.execute(() -> {
            try {
                Bitmap bitmap = decodeBitmap(uri);
                List<MushroomDetector.Detection> results = detector.detect(bitmap);
                runOnUiThread(() -> {
                    selectedImage.setImageBitmap(bitmap);
                    showResults(results, bitmap.getWidth(), bitmap.getHeight(), false, -1);
                });
            } catch (Exception error) {
                Log.e(TAG, "Image inference failed", error);
                runOnUiThread(() -> {
                    Toast.makeText(this, "無法讀取或辨識此圖片。", Toast.LENGTH_LONG).show();
                    showMenu();
                });
            }
        });
    }

    private void showResults(List<MushroomDetector.Detection> results, int width, int height,
                             boolean centerCrop, float fps) {
        overlay.setResults(results, width, height, centerCrop);
        String summary;
        if (results.isEmpty()) {
            summary = getString(R.string.no_detection);
        } else {
            MushroomDetector.Detection strongest = results.get(0);
            summary = String.format(Locale.TAIWAN, "%s  %.0f%%",
                    strongest.label(), strongest.score * 100f);
        }
        if (fps >= 0) {
            summary += String.format(Locale.TAIWAN, "\nFPS: %.1f", fps);
        }
        statusText.setText(summary);
    }

    private Bitmap decodeBitmap(Uri uri) throws IOException {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.Source source = ImageDecoder.createSource(getContentResolver(), uri);
            return ImageDecoder.decodeBitmap(source, (decoder, info, src) -> {
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                decoder.setTargetSampleSize(calculateSampleSize(
                        info.getSize().getWidth(), info.getSize().getHeight(), 1600));
            });
        }
        try (InputStream stream = getContentResolver().openInputStream(uri)) {
            Bitmap bitmap = BitmapFactory.decodeStream(stream);
            if (bitmap == null) {
                throw new IOException("Unsupported image");
            }
            return bitmap;
        }
    }

    private static int calculateSampleSize(int width, int height, int maxDimension) {
        int sample = 1;
        while (Math.max(width / sample, height / sample) > maxDimension) {
            sample *= 2;
        }
        return sample;
    }

    private static int clamp(int value) {
        return Math.max(0, Math.min(255, value));
    }

    private static boolean isEmulator() {
        return Build.FINGERPRINT.startsWith("generic")
                || Build.FINGERPRINT.contains("emulator")
                || Build.MODEL.contains("Emulator")
                || Build.MODEL.contains("sdk_gphone");
    }

    private static final class CameraFrameConverter {
        private final Matrix rotationMatrix = new Matrix();
        private final RectF rotatedBounds = new RectF();
        private final Paint rotationPaint = new Paint(Paint.FILTER_BITMAP_FLAG);
        private int[] argb;
        private Bitmap rawBitmap;
        private Bitmap rotatedBitmap;
        private android.graphics.Canvas rotatedCanvas;

        Bitmap convert(ImageProxy image) {
            int width = image.getWidth();
            int height = image.getHeight();
            ensureRawBuffer(width, height);
            ImageProxy.PlaneProxy yPlane = image.getPlanes()[0];
            ImageProxy.PlaneProxy uPlane = image.getPlanes()[1];
            ImageProxy.PlaneProxy vPlane = image.getPlanes()[2];
            ByteBuffer yBuffer = yPlane.getBuffer();
            ByteBuffer uBuffer = uPlane.getBuffer();
            ByteBuffer vBuffer = vPlane.getBuffer();

            for (int y = 0; y < height; y++) {
                int yRow = y * yPlane.getRowStride();
                int uRow = (y / 2) * uPlane.getRowStride();
                int vRow = (y / 2) * vPlane.getRowStride();
                for (int x = 0; x < width; x++) {
                    int yValue = yBuffer.get(yRow + x * yPlane.getPixelStride()) & 0xff;
                    int uOffset = uRow + (x / 2) * uPlane.getPixelStride();
                    int vOffset = vRow + (x / 2) * vPlane.getPixelStride();
                    int uValue = (uBuffer.get(uOffset) & 0xff) - 128;
                    int vValue = (vBuffer.get(vOffset) & 0xff) - 128;
                    int r = clamp((int) (yValue + 1.402f * vValue));
                    int g = clamp((int) (yValue - 0.344136f * uValue - 0.714136f * vValue));
                    int b = clamp((int) (yValue + 1.772f * uValue));
                    argb[y * width + x] = 0xff000000 | (r << 16) | (g << 8) | b;
                }
            }
            rawBitmap.setPixels(argb, 0, width, 0, 0, width, height);

            int rotation = image.getImageInfo().getRotationDegrees();
            if (rotation == 0) {
                return rawBitmap;
            }
            rotationMatrix.reset();
            rotationMatrix.setRotate(rotation);
            rotatedBounds.set(0, 0, width, height);
            rotationMatrix.mapRect(rotatedBounds);
            rotationMatrix.postTranslate(-rotatedBounds.left, -rotatedBounds.top);
            ensureRotatedBuffer(Math.round(rotatedBounds.width()), Math.round(rotatedBounds.height()));
            rotatedCanvas.drawColor(android.graphics.Color.BLACK);
            rotatedCanvas.drawBitmap(rawBitmap, rotationMatrix, rotationPaint);
            return rotatedBitmap;
        }

        private void ensureRawBuffer(int width, int height) {
            if (rawBitmap != null && rawBitmap.getWidth() == width && rawBitmap.getHeight() == height) {
                return;
            }
            if (rawBitmap != null) {
                rawBitmap.recycle();
            }
            argb = new int[width * height];
            rawBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
        }

        private void ensureRotatedBuffer(int width, int height) {
            if (rotatedBitmap != null && rotatedBitmap.getWidth() == width
                    && rotatedBitmap.getHeight() == height) {
                return;
            }
            if (rotatedBitmap != null) {
                rotatedBitmap.recycle();
            }
            rotatedBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
            rotatedCanvas = new android.graphics.Canvas(rotatedBitmap);
        }
    }

    private void stopCamera() {
        if (cameraProvider != null) {
            cameraProvider.unbindAll();
        }
    }

    @Override
    protected void onDestroy() {
        stopCamera();
        inferenceExecutor.shutdown();
        if (detector != null) {
            detector.close();
        }
        super.onDestroy();
    }
}
