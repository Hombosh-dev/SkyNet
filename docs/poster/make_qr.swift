import CoreImage
import AppKit
let url = CommandLine.arguments[1]
let out = CommandLine.arguments[2]
let f = CIFilter(name: "CIQRCodeGenerator")!
f.setValue(url.data(using: .utf8), forKey: "inputMessage")
f.setValue("M", forKey: "inputCorrectionLevel")
let img = f.outputImage!
let ctx = CIContext()
let scaled = img.transformed(by: CGAffineTransform(scaleX: 1, y: 1))
let cg = ctx.createCGImage(scaled, from: scaled.extent)!
let rep = NSBitmapImageRep(cgImage: cg)
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: out))
// verify by decoding a 10x upscale
let up = img.transformed(by: CGAffineTransform(scaleX: 10, y: 10))
let det = CIDetector(ofType: CIDetectorTypeQRCode, context: ctx, options: [CIDetectorAccuracy: CIDetectorAccuracyHigh])!
let feats = det.features(in: up)
print("modules:", Int(img.extent.width), "decoded:", (feats.first as? CIQRCodeFeature)?.messageString ?? "NONE")
