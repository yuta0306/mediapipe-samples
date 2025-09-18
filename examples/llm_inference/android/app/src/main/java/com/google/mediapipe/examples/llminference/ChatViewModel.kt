package com.google.mediapipe.examples.llminference

import android.content.Context
import android.os.SystemClock
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.CreationExtras
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asExecutor
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlin.math.max

class ChatViewModel(
    private var inferenceModel: InferenceModel
) : ViewModel() {

    private val _uiState: MutableStateFlow<UiState> = MutableStateFlow(inferenceModel.uiState)
    val uiState: StateFlow<UiState> =_uiState.asStateFlow()

    private val _tokensRemaining = MutableStateFlow(-1)
    val tokensRemaining: StateFlow<Int> = _tokensRemaining.asStateFlow()

    private val _textInputEnabled: MutableStateFlow<Boolean> = MutableStateFlow(true)
    val isTextInputEnabled: StateFlow<Boolean> = _textInputEnabled.asStateFlow()

    private val _tokensPerSecond = MutableStateFlow(0.0)
    val tokensPerSecond: StateFlow<Double> = _tokensPerSecond.asStateFlow()
    private val _decodeTokensPerSecond = MutableStateFlow(0.0)
    val decodeTokensPerSecond: StateFlow<Double> = _decodeTokensPerSecond.asStateFlow()

    private var genStartTimeNs: Long = 0L
    private var genTokenCount: Int = 0
    private var generatedText = StringBuilder()
    private var decodeStartTimeNs: Long = 0L

    fun resetInferenceModel(newModel: InferenceModel) {
        inferenceModel = newModel
        _uiState.value = inferenceModel.uiState
    }

    fun sendMessage(userMessage: String) {
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.value.addMessage(userMessage, USER_PREFIX)
            _uiState.value.createLoadingMessage()
            setInputEnabled(false)
            genStartTimeNs = SystemClock.elapsedRealtimeNanos()
            genTokenCount = 0
            _tokensPerSecond.value = 0.0
            generatedText.clear()
            decodeStartTimeNs = 0L
            _decodeTokensPerSecond.value = 0.0
            try {
                val asyncInference =  inferenceModel.generateResponseAsync(userMessage, { partialResult, done ->
                    _uiState.value.appendMessage(partialResult)
                    // Update cumulative generated text and compute tokens/sec
                    generatedText.append(partialResult)
                    val elapsedSec = (SystemClock.elapsedRealtimeNanos() - genStartTimeNs) / 1_000_000_000.0
                    if (elapsedSec > 0) {
                        val tokensNow = try { inferenceModel.estimateTokenSize(generatedText.toString()) } catch (_: Exception) { 0 }
                        if (tokensNow >= 0) {
                            genTokenCount = tokensNow
                            _tokensPerSecond.value = genTokenCount / elapsedSec
                        }
                    }
                    // Start decode-only timer on first non-empty token
                    if (decodeStartTimeNs == 0L && partialResult.isNotEmpty()) {
                        decodeStartTimeNs = SystemClock.elapsedRealtimeNanos()
                    }
                    if (decodeStartTimeNs > 0L) {
                        val elapsedDecodeSec = (SystemClock.elapsedRealtimeNanos() - decodeStartTimeNs) / 1_000_000_000.0
                        if (elapsedDecodeSec > 0) {
                            _decodeTokensPerSecond.value = genTokenCount / elapsedDecodeSec
                        }
                    }
                    if (done) {
                        // Finalize metrics (ensure last update)
                        val finalElapsedSec = (SystemClock.elapsedRealtimeNanos() - genStartTimeNs) / 1_000_000_000.0
                        if (finalElapsedSec > 0) {
                            val tokensNow = try { inferenceModel.estimateTokenSize(generatedText.toString()) } catch (_: Exception) { genTokenCount }
                            genTokenCount = tokensNow
                            _tokensPerSecond.value = genTokenCount / finalElapsedSec
                        }
                        if (decodeStartTimeNs > 0L) {
                            val finalElapsedDecodeSec = (SystemClock.elapsedRealtimeNanos() - decodeStartTimeNs) / 1_000_000_000.0
                            if (finalElapsedDecodeSec > 0) {
                                _decodeTokensPerSecond.value = genTokenCount / finalElapsedDecodeSec
                            }
                        }
                        setInputEnabled(true)
                    } else {
                        // Reduce current token count (estimate only). sizeInTokens() will be used
                        // when computation is done
                        _tokensRemaining.update { max(0, it - 1) }
                    }
                })
                // Once the inference is done, recompute the remaining size in tokens
                asyncInference.addListener({
                    viewModelScope.launch(Dispatchers.IO) {
                        recomputeSizeInTokens(userMessage)
                    }
                }, Dispatchers.Main.asExecutor())
            } catch (e: Exception) {
                _uiState.value.addMessage(e.localizedMessage ?: "Unknown Error", MODEL_PREFIX)
                _tokensPerSecond.value = 0.0
                _decodeTokensPerSecond.value = 0.0
                setInputEnabled(true)
            }
        }
    }

    private fun setInputEnabled(isEnabled: Boolean) {
        _textInputEnabled.value = isEnabled
    }

    fun recomputeSizeInTokens(message: String) {
        val remainingTokens = inferenceModel.estimateTokensRemaining(message)
        _tokensRemaining.value = remainingTokens
    }

    companion object {
        fun getFactory(context: Context) = object : ViewModelProvider.Factory {
            override fun <T : ViewModel> create(modelClass: Class<T>, extras: CreationExtras): T {
                val inferenceModel = InferenceModel.getInstance(context)
                return ChatViewModel(inferenceModel) as T
            }
        }
    }
}
