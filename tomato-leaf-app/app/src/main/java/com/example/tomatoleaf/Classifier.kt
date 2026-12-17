package com.example.tomatoleaf

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import java.io.ByteArrayOutputStream
import java.nio.FloatBuffer
import kotlin.math.exp

data class Prediction(val label: String, val confidence: Float)

/** box: koordinat ternormalisasi 0..1 (left, top, right, bottom) terhadap gambar asli. */
data class ClassificationResult(val top: List<Prediction>, val box: RectF)

class Classifier(context: Context) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val size: Int
    val labels: List<String>

    init {
        session = env.createSession(readModel(context), OrtSession.SessionOptions())
        inputName = session.inputNames.first()
        val shape = (session.inputInfo[inputName]!!.info as TensorInfo).shape
        size = if (shape.size == 4 && shape[2] > 0) shape[2].toInt() else 128
        labels = context.assets.open("labels.txt").bufferedReader().useLines { lines ->
            lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
        }
    }

    /** Model bisa berupa model.onnx atau beberapa bagian model.onnx.part00, part01, ... */
    private fun readModel(context: Context): ByteArray {
        val parts = (context.assets.list("") ?: emptyArray())
            .filter { it.startsWith("model.onnx.part") }
            .sorted()
        if (parts.isNotEmpty()) {
            val out = ByteArrayOutputStream()
            for (name in parts) {
                context.assets.open(name).use { it.copyTo(out) }
            }
            return out.toByteArray()
        }
        return context.assets.open("model.onnx").use { it.readBytes() }
    }

    fun classify(bitmap: Bitmap): ClassificationResult {
        val scaled = Bitmap.createScaledBitmap(bitmap, size, size, true)
        val n = size * size
        val pixels = IntArray(n)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        val data = FloatArray(3 * n)
        for (i in 0 until n) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF) / 255f
            val g = ((p shr 8) and 0xFF) / 255f
            val b = (p and 0xFF) / 255f
            data[i] = (r - MEAN[0]) / STD[0]
            data[n + i] = (g - MEAN[1]) / STD[1]
            data[2 * n + i] = (b - MEAN[2]) / STD[2]
        }
        if (scaled !== bitmap) scaled.recycle()

        val shape = longArrayOf(1, 3, size.toLong(), size.toLong())
        val result = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape).use { input ->
            session.run(mapOf(inputName to input)).use { output ->
                @Suppress("UNCHECKED_CAST")
                val logits = (output.get("logits").get() as OnnxTensor).value as Array<FloatArray>
                @Suppress("UNCHECKED_CAST")
                val boxes = (output.get("box").get() as OnnxTensor).value as Array<FloatArray>

                val l = logits[0]
                var maxLogit = l[0]
                for (v in l) if (v > maxLogit) maxLogit = v
                val ex = FloatArray(l.size) { exp(l[it] - maxLogit) }
                val sum = ex.sum()
                val top = ex.indices
                    .sortedByDescending { ex[it] }
                    .take(3)
                    .map { Prediction(labels.getOrElse(it) { "kelas $it" }, ex[it] / sum) }

                val b = boxes[0]
                val rect = RectF(
                    b[0].coerceIn(0f, 1f), b[1].coerceIn(0f, 1f),
                    b[2].coerceIn(0f, 1f), b[3].coerceIn(0f, 1f)
                )
                ClassificationResult(top, rect)
            }
        }
        return result
    }

    override fun close() {
        session.close()
    }

    companion object {
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }
}
