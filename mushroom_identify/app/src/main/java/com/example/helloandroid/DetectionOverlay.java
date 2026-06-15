package com.example.helloandroid;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public final class DetectionOverlay extends View {
    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textBackgroundPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private List<MushroomDetector.Detection> detections = new ArrayList<>();
    private int sourceWidth = 1;
    private int sourceHeight = 1;
    private boolean centerCrop;

    public DetectionOverlay(Context context, AttributeSet attrs) {
        super(context, attrs);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(5f);
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(38f);
        textPaint.setFakeBoldText(true);
        textBackgroundPaint.setStyle(Paint.Style.FILL);
    }

    public void setResults(List<MushroomDetector.Detection> results, int width, int height,
                           boolean crop) {
        detections = new ArrayList<>(results);
        sourceWidth = Math.max(1, width);
        sourceHeight = Math.max(1, height);
        centerCrop = crop;
        invalidate();
    }

    public void clear() {
        detections.clear();
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float scale = centerCrop
                ? Math.max(getWidth() / (float) sourceWidth, getHeight() / (float) sourceHeight)
                : Math.min(getWidth() / (float) sourceWidth, getHeight() / (float) sourceHeight);
        float dx = (getWidth() - sourceWidth * scale) / 2f;
        float dy = (getHeight() - sourceHeight * scale) / 2f;

        for (MushroomDetector.Detection detection : detections) {
            int color = detection.classIndex == 1 ? Color.rgb(211, 47, 47) : Color.rgb(46, 125, 50);
            boxPaint.setColor(color);
            textBackgroundPaint.setColor(color);
            RectF box = new RectF(
                    detection.box.left * scale + dx,
                    detection.box.top * scale + dy,
                    detection.box.right * scale + dx,
                    detection.box.bottom * scale + dy);
            canvas.drawRect(box, boxPaint);

            String label = String.format(Locale.TAIWAN, "%s %.0f%%",
                    detection.label(), detection.score * 100f);
            float textWidth = textPaint.measureText(label);
            float labelTop = Math.max(0, box.top - 46f);
            canvas.drawRect(box.left, labelTop, box.left + textWidth + 20f,
                    labelTop + 46f, textBackgroundPaint);
            canvas.drawText(label, box.left + 10f, labelTop + 36f, textPaint);
        }
    }
}
