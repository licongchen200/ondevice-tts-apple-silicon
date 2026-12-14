// Apple system TTS harness: AVSpeechSynthesizer.write(_:toBufferCallback:) (the API an app uses to get audio).
// Build: swiftc -O apple_tts.swift -o apple_tts
// Usage: apple_tts <corpus.jsonl> <voice-identifier> <langs comma list, e.g. en or zh,mix> <out_dir> <system tag> [reps]
// Writes <out_dir>/<tag>/<id>.wav (last repetition) and prints one JSON line per item to stdout.
import AVFoundation
import Foundation

let a = CommandLine.arguments
guard a.count >= 6 else { fputs("usage: apple_tts corpus voice langs out tag [reps]\n", stderr); exit(2) }
let corpus = a[1], voiceID = a[2], langs = Set(a[3].split(separator: ",").map(String.init)), outDir = a[4], tag = a[5]
let reps = a.count > 6 ? Int(a[6])! : 3
guard let voice = AVSpeechSynthesisVoice.speechVoices().first(where: { $0.identifier == voiceID }) ?? AVSpeechSynthesisVoice(identifier: voiceID) else { fputs("voice not found: \(voiceID)\n", stderr); exit(3) }
let dir = URL(fileURLWithPath: outDir).appendingPathComponent(tag)
try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }
func cpuSeconds() -> Double {
    var r = rusage(); getrusage(RUSAGE_SELF, &r)
    return Double(r.ru_utime.tv_sec + r.ru_stime.tv_sec) + Double(r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e6
}

final class Done: NSObject, AVSpeechSynthesizerDelegate {
    var finished = false
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) { finished = true }
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) { finished = true }
}
let synth = AVSpeechSynthesizer()
let doneFlag = Done()
synth.delegate = doneFlag

/// Synthesises one utterance; returns (time to first non-empty buffer, total time, samples, sample rate).
func run(_ text: String) -> (Double, Double, [Float], Double) {
    let u = AVSpeechUtterance(string: text)
    u.voice = voice
    var first = -1.0, done = false, samples: [Float] = [], rate = 0.0
    doneFlag.finished = false
    let t0 = now()
    synth.write(u) { buf in
        guard let pcm = buf as? AVAudioPCMBuffer else { return }
        if pcm.frameLength == 0 { done = true; return }
        if first < 0 { first = now() - t0 }
        rate = pcm.format.sampleRate
        let n = Int(pcm.frameLength)
        if let f = pcm.floatChannelData { samples.append(contentsOf: UnsafeBufferPointer(start: f[0], count: n)) }
        else if let i = pcm.int16ChannelData { samples.append(contentsOf: UnsafeBufferPointer(start: i[0], count: n).map { Float($0) / 32768 }) }
    }
    let deadline = Date().addingTimeInterval(60)
    while !(done || doneFlag.finished) && Date() < deadline { RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.002)) }
    let t = now() - t0
    if !(done || doneFlag.finished) { fputs("timeout: \(text)\n", stderr) }
    return (first, t, samples, rate)
}

func writeWav(_ x: [Float], _ sr: Double, _ url: URL) throws {
    let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sr, channels: 1, interleaved: false)!
    let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(max(1, x.count)))!
    buf.frameLength = AVAudioFrameCount(x.count)
    x.withUnsafeBufferPointer { buf.floatChannelData![0].update(from: $0.baseAddress!, count: x.count) }
    let f = try AVAudioFile(forWriting: url, settings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sr,
        AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false])
    try f.write(from: buf)
}

// Cold start: first utterance after process start (voice assets load lazily in the speech service).
let tCold = now(); _ = run("Hello."); let cold = now() - tCold
fputs("[\(tag)] cold first call \(String(format: "%.3f", cold)) s\n", stderr)

let lines = try String(contentsOfFile: corpus, encoding: .utf8).split(separator: "\n")
for line in lines {
    let item = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
    guard langs.contains(item["lang"] as! String) else { continue }
    let text = item["text"] as! String, id = item["id"] as! String
    var ttfa: [Double] = [], total: [Double] = [], cpu: [Double] = []
    var last: ([Float], Double) = ([], 0)
    for _ in 0..<reps {
        let c0 = cpuSeconds()
        let (f, t, x, sr) = run(text)
        cpu.append(cpuSeconds() - c0); ttfa.append(f); total.append(t); last = (x, sr)
    }
    let wav = dir.appendingPathComponent("\(id).wav")
    if !last.0.isEmpty { try writeWav(last.0, last.1, wav) }
    let rec: [String: Any] = ["system": tag, "id": id, "ttfa_s": ttfa, "total_s": total, "cpu_s": cpu,
        "audio_s": last.1 > 0 ? Double(last.0.count) / last.1 : 0, "sr": last.1, "wav": wav.path, "cold_s": cold]
    print(String(data: try JSONSerialization.data(withJSONObject: rec), encoding: .utf8)!)
    fflush(stdout)
}
