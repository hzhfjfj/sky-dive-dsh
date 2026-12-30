import Foundation
import Vision
import ImageIO
import CoreGraphics

guard CommandLine.arguments.count >= 2 else {
    FileHandle.standardError.write(Data("usage: macos-ocr IMAGE [lang,lang]\n".utf8))
    exit(2)
}

let path = CommandLine.arguments[1]
let languages: [String]
if CommandLine.arguments.count > 2 {
    languages = CommandLine.arguments[2]
        .split(separator: ",")
        .map { String($0).trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
} else {
    languages = ["zh-Hans", "en-US"]
}

let url = URL(fileURLWithPath: path)
guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
    FileHandle.standardError.write(Data("cannot read image: \(path)\n".utf8))
    exit(1)
}

func recognize(level: VNRequestTextRecognitionLevel, correction: Bool) throws -> [VNRecognizedTextObservation] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = level
    request.usesLanguageCorrection = correction
    request.recognitionLanguages = languages
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    try handler.perform([request])
    return request.results ?? []
}

// Accurate recognition is preferred, but some macOS builds reject it (for
// example with unknownError in headless sessions). Fall back to the fast path
// instead of failing the whole read.
var observations: [VNRecognizedTextObservation] = []
var lastError: Error?
do {
    observations = try recognize(level: .accurate, correction: true)
} catch {
    lastError = error
    do {
        observations = try recognize(level: .fast, correction: false)
        lastError = nil
    } catch {
        lastError = error
    }
}
if let error = lastError {
    let ns = error as NSError
    FileHandle.standardError.write(Data("OCR failed: \(ns.domain) \(ns.code) \(ns.userInfo)\n".utf8))
    exit(1)
}

let height = CGFloat(image.height)
var lines: [[String: Any]] = []
for observation in observations {
    guard let candidate = observation.topCandidates(1).first else { continue }
    let box = observation.boundingBox
    // Vision's bounding boxes use a bottom-left origin. Convert to a
    // top-left pixel y so entries can be compared by screen position.
    let y = Int((1.0 - box.origin.y - box.size.height) * height)
    lines.append(["text": candidate.string, "y": y])
}

if let data = try? JSONSerialization.data(withJSONObject: lines, options: []),
   let output = String(data: data, encoding: .utf8) {
    print(output)
} else {
    print("[]")
}
