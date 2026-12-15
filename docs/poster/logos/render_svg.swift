import AppKit
let src = CommandLine.arguments[1], out = CommandLine.arguments[2]
let width = CGFloat(Double(CommandLine.arguments[3])!)
guard let img = NSImage(contentsOf: URL(fileURLWithPath: src)) else { print("load failed"); exit(1) }
let ratio = img.size.height / img.size.width
let size = NSSize(width: width, height: width * ratio)
let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width), pixelsHigh: Int(size.height), bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
img.draw(in: NSRect(origin: .zero, size: size))
NSGraphicsContext.restoreGraphicsState()
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: out))
print("ok", Int(size.width), Int(size.height))
