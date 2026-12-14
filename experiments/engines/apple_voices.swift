import AVFoundation
for v in AVSpeechSynthesisVoice.speechVoices() where v.language.hasPrefix("en") || v.language.hasPrefix("zh") {
    let q: String
    switch v.quality { case .premium: q = "premium"; case .enhanced: q = "enhanced"; default: q = "default" }
    print("\(v.language)\t\(q)\t\(v.name)\t\(v.identifier)")
}
