# Generates a real spoken clip (Windows built-in TTS) with no transcript sidecar,
# so ingesting it exercises Whisper speech-to-text end to end.
param([string]$Out = "$PSScriptRoot\..\..\sample_data\corpus\vector_db_lecture.wav")
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile($Out)
$s.Speak("Welcome to this short lecture on vector databases. A vector database stores embeddings produced by neural networks. To find similar items quickly it builds an approximate nearest neighbour index, such as a hierarchical navigable small world graph. Later in the lecture we discuss how product quantization compresses vectors to reduce memory usage, and how to choose between recall and latency.")
$s.Dispose()
Write-Output "wrote $Out"
