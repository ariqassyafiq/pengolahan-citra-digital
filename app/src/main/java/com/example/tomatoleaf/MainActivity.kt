package com.example.tomatoleaf

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.exifinterface.media.ExifInterface
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private var classifier: Classifier? = null
    private lateinit var imageView: ImageView
    private lateinit var resultText: TextView
    private lateinit var btnGallery: Button
    private lateinit var btnCamera: Button

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            if (uri != null) loadUri(uri)
        }

    private val takePhoto =
        registerForActivityResult(ActivityResultContracts.TakePicturePreview()) { bmp ->
            if (bmp != null) analyze(bmp)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        imageView = findViewById(R.id.imageView)
        resultText = findViewById(R.id.resultText)
        btnGallery = findViewById(R.id.btnGallery)
        btnCamera = findViewById(R.id.btnCamera)

        btnGallery.setOnClickListener { pickImage.launch("image/*") }
        btnCamera.setOnClickListener { takePhoto.launch(null) }

        setButtons(false)
        resultText.text = "Memuat model…"
        thread {
            try {
                val c = Classifier(applicationContext)
                runOnUiThread {
                    classifier = c
                    setButtons(true)
                    resultText.text = "Pilih foto daun tomat dari galeri atau kamera."
                }
            } catch (e: Throwable) {
                runOnUiThread { resultText.text = "Gagal memuat model: ${e.message}" }
            }
        }
    }

    override fun onDestroy() {
        classifier?.close()
        super.onDestroy()
    }

    private fun setButtons(enabled: Boolean) {
        btnGallery.isEnabled = enabled
        btnCamera.isEnabled = enabled
    }

    private fun loadUri(uri: Uri) {
        resultText.text = "Membaca foto…"
        thread {
            val bmp = try {
                decodeBitmap(uri)
            } catch (e: Throwable) {
                null
            }
            runOnUiThread {
                if (bmp == null) {
                    resultText.text = "Foto tidak bisa dibaca."
                } else {
                    analyze(bmp)
                }
            }
        }
    }

    private fun decodeBitmap(uri: Uri): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / sample > MAX_SIDE) sample *= 2

        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        val bmp = contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: return null

        val orientation = try {
            contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (e: Throwable) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }

    private fun analyze(bmp: Bitmap) {
        val c = classifier ?: return
        setButtons(false)
        resultText.text = "Menganalisis…"
        thread {
            val out: Pair<ClassificationResult, Bitmap>? = try {
                val r = c.classify(bmp)
                Pair(r, drawBox(bmp, r))
            } catch (e: Throwable) {
                null
            }
            runOnUiThread {
                setButtons(true)
                if (out == null) {
                    resultText.text = "Gagal menganalisis foto."
                } else {
                    imageView.setImageBitmap(out.second)
                    resultText.text = describe(out.first)
                }
            }
        }
    }

    private fun drawBox(src: Bitmap, r: ClassificationResult): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val w = out.width.toFloat()
        val h = out.height.toFloat()
        val rect = RectF(r.box.left * w, r.box.top * h, r.box.right * w, r.box.bottom * h)

        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.RED
            style = Paint.Style.STROKE
            strokeWidth = maxOf(4f, minOf(w, h) / 120f)
        }
        canvas.drawRect(rect, boxPaint)

        val best = r.top[0]
        val text = "${pretty(best.label)} ${(best.confidence * 100).toInt()}%"
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = maxOf(28f, minOf(w, h) / 18f)
            isFakeBoldText = true
        }
        val bgPaint = Paint().apply { color = Color.RED }
        val tw = textPaint.measureText(text)
        val th = textPaint.textSize
        val x = rect.left.coerceIn(0f, maxOf(0f, w - tw - 16f))
        val y = if (rect.top - th - 16f >= 0f) rect.top - th - 16f else rect.top
        canvas.drawRect(x, y, x + tw + 16f, y + th + 16f, bgPaint)
        canvas.drawText(text, x + 8f, y + th, textPaint)
        return out
    }

    private fun describe(r: ClassificationResult): String {
        val sb = StringBuilder()
        val best = r.top[0]
        sb.append("Prediksi: ${pretty(best.label)} (${(best.confidence * 100).toInt()}%)\n\n")
        sb.append("3 teratas:\n")
        r.top.forEachIndexed { i, p ->
            sb.append("${i + 1}. ${pretty(p.label)} - ${(p.confidence * 100).toInt()}%\n")
        }
        if (best.confidence < 0.5f) {
            sb.append("\nKeyakinan rendah, hasil mungkin kurang akurat.")
        }
        sb.append("\nHasil ini hanya alat bantu, bukan diagnosis pasti.")
        return sb.toString()
    }

    private fun pretty(label: String): String =
        label.replace('_', ' ').replaceFirstChar { it.uppercase() }

    companion object {
        private const val MAX_SIDE = 1600
    }
}
