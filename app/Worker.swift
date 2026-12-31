// Fieldnotes --worker: reads one JSON request per line, answers one JSON line each.
// Everything Apple-native lives here: PhotoKit, Vision, sound classification, camera movement.
import AVFoundation
import AppKit
import CoreImage
import Photos
import SoundAnalysis
import Vision

typealias JSON = [String: Any]
struct Fail: LocalizedError {
    let errorDescription: String?
    init(_ s: String) { errorDescription = s }
}
func r3(_ x: Double) -> Double { x.isFinite ? (x * 1000).rounded() / 1000 : 0 }

/// Reading requests, video and Vision all block their thread. Swift's own pool has one thread per core and never adds more, so on a
/// Mac with few cores blocked requests could fill it and wait forever for work that needed a thread too. These threads can grow.
final class Threads: TaskExecutor {
    let queue = DispatchQueue(label: "fieldnotes.requests", attributes: .concurrent)
    func enqueue(_ job: consuming ExecutorJob) {
        let j = UnownedJob(job)
        let me = asUnownedTaskExecutor()
        queue.async { j.runSynchronously(on: me) }
    }
}

enum Worker {
    static let threads = Threads()
    static let outLock = NSLock()
    static func send(_ j: JSON) {
        guard var d = try? JSONSerialization.data(withJSONObject: j) else { return }
        d.append(10)
        outLock.lock()
        FileHandle.standardOutput.write(d)
        outLock.unlock()
    }

    static func main() async { await withTaskExecutorPreference(threads) { await serve() } }

    static func serve() async {
        await withTaskGroup(of: Void.self) { group in
            while let line = readLine() {  // the engine limits how many requests are open at once
                guard let q = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? JSON, let n = q["n"] as? Int else { continue }
                group.addTask {
                    do {
                        var a = try await handle(q)
                        a["n"] = n
                        a["ok"] = true
                        send(a)
                    } catch { send(["n": n, "ok": false, "error": error.localizedDescription]) }
                }
            }
        }
    }

    static func handle(_ q: JSON) async throws -> JSON {
        switch q["cmd"] as? String {
        case "inventory": return try inventory(q["out"] as! String)
        case "analyze": return try await analyze(q)
        case "frames": return try await frames(q)
        case "trace": return try await trace(q)
        case "original": return try await original(q["id"] as! String, q["dir"] as! String)
        case "access": return ["status": PHPhotoLibrary.authorizationStatus(for: .readWrite).rawValue]
        default: throw Fail("Unknown request")
        }
    }

    // MARK: Photos library

    static func checkAccess() throws {
        let s = PHPhotoLibrary.authorizationStatus(for: .readWrite)
        guard s == .authorized || s == .limited else { throw Fail("Fieldnotes needs access to Photos.") }
    }

    static func inventory(_ out: String) throws -> JSON {
        try checkAccess()
        let o = PHFetchOptions()
        o.includeHiddenAssets = false
        o.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        let all = PHAsset.fetchAssets(with: o)
        FileManager.default.createFile(atPath: out, contents: nil)
        guard let f = FileHandle(forWritingAtPath: out) else { throw Fail("Can't write the inventory") }
        var buf = Data()
        var count = 0
        for i in 0..<all.count {
            autoreleasepool {
                let a = all.object(at: i)
                guard a.mediaType == .image || a.mediaType == .video, !a.isHidden else { return }
                var r: JSON = [
                    "id": a.localIdentifier, "mod": a.modificationDate?.timeIntervalSince1970 ?? 0,
                    "time": a.creationDate?.timeIntervalSince1970 ?? 0, "video": a.mediaType == .video,
                    "duration": a.duration, "w": a.pixelWidth, "h": a.pixelHeight, "fav": a.isFavorite,
                    "screen": a.mediaSubtypes.contains(.photoScreenshot), "hfr": a.mediaSubtypes.contains(.videoHighFrameRate), "adj": a.hasAdjustments,
                ]
                if let l = a.location {
                    r["lat"] = l.coordinate.latitude
                    r["lon"] = l.coordinate.longitude
                    r["alt"] = l.altitude
                }
                if let d = try? JSONSerialization.data(withJSONObject: r) {
                    buf.append(d)
                    buf.append(10)
                    count += 1
                }
            }
            if buf.count > 1 << 20 {
                f.write(buf)
                buf.removeAll()
            }
        }
        f.write(buf)
        try f.close()
        return ["count": count]
    }

    static func asset(_ id: String) throws -> PHAsset {
        try checkAccess()
        guard let a = PHAsset.fetchAssets(withLocalIdentifiers: [id], options: nil).firstObject else { throw Fail("No longer in Photos") }
        return a
    }

    static func original(_ id: String, _ dir: String) async throws -> JSON {
        let a = try asset(id)
        let all = PHAssetResource.assetResources(for: a)
        let want: PHAssetResourceType = a.mediaType == .video ? .video : .photo
        guard let r = all.first(where: { $0.type == want }) else { throw Fail("Photos has no original for this item") }
        let folder = URL(fileURLWithPath: dir)
        let dest = folder.appendingPathComponent(r.originalFilename)
        let part = folder.appendingPathComponent("." + UUID().uuidString + ".partial")
        let o = PHAssetResourceRequestOptions()
        o.isNetworkAccessAllowed = true
        do { try await PHAssetResourceManager.default().writeData(for: r, toFile: part, options: o) } catch {
            try? FileManager.default.removeItem(at: part)
            throw error
        }
        var final = dest
        var k = 2
        while FileManager.default.fileExists(atPath: final.path) {
            final = folder.appendingPathComponent("\(dest.deletingPathExtension().lastPathComponent)-\(k).\(dest.pathExtension)")
            k += 1
        }
        try FileManager.default.moveItem(at: part, to: final)
        return ["path": final.path]
    }

    /// Smallest version good enough to understand the clip. Never the full original when Photos has a lighter one.
    static func avAsset(_ a: PHAsset, network: Bool) async throws -> AVAsset {
        let o = PHVideoRequestOptions()
        o.isNetworkAccessAllowed = network
        o.deliveryMode = .mediumQualityFormat
        o.version = .current
        return try await withCheckedThrowingContinuation { c in
            PHImageManager.default().requestAVAsset(forVideo: a, options: o) { v, _, info in
                if let v {
                    c.resume(returning: v)
                } else if info?[PHImageResultIsInCloudKey] as? Bool == true && !network {
                    c.resume(throwing: Fail("Only in iCloud"))
                } else {
                    c.resume(throwing: (info?[PHImageErrorKey] as? Error) ?? Fail("Photos could not open this video"))
                }
            }
        }
    }

    static func image(_ a: PHAsset, network: Bool) async throws -> CGImage {
        let o = PHImageRequestOptions()
        o.isNetworkAccessAllowed = network
        o.deliveryMode = .highQualityFormat
        o.resizeMode = .fast
        let ns: NSImage = try await withCheckedThrowingContinuation { c in
            PHImageManager.default().requestImage(for: a, targetSize: CGSize(width: 1024, height: 1024), contentMode: .aspectFit, options: o) { i, info in
                if let i {
                    c.resume(returning: i)
                } else if info?[PHImageResultIsInCloudKey] as? Bool == true && !network {
                    c.resume(throwing: Fail("Only in iCloud"))
                } else {
                    c.resume(throwing: (info?[PHImageErrorKey] as? Error) ?? Fail("Photos could not open this picture"))
                }
            }
        }
        guard let cg = ns.cgImage(forProposedRect: nil, context: nil, hints: nil) else { throw Fail("Unreadable picture") }
        return cg
    }

    // MARK: Analysis

    static func analyze(_ q: JSON) async throws -> JSON {
        let network = q["network"] as? Bool ?? true
        let video = q["video"] as? Bool ?? false
        if video {
            let av: AVAsset
            if let p = q["path"] as? String {
                av = AVURLAsset(url: URL(fileURLWithPath: p))
            } else {
                av = try await avAsset(asset(q["id"] as! String), network: network)
            }
            if q["sound_only"] as? Bool == true {  // better speech or sound rules never force the pictures to be read again
                guard let a = try await av.loadTracks(withMediaType: .audio).first else { return [:] }
                return ["audio": (try? sound(av, a, q["wav"] as? String)) ?? ["error": "unreadable"]]
            }
            return try await clip(av, wav: q["wav"] as? String)
        }
        let cg: CGImage
        if let p = q["path"] as? String {
            guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil),
                let i = CGImageSourceCreateThumbnailAtIndex(
                    s, 0,
                    [
                        kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                        kCGImageSourceThumbnailMaxPixelSize: 1024,
                    ] as CFDictionary)
            else { throw Fail("Unreadable picture") }
            cg = i
        } else {
            cg = try await image(asset(q["id"] as! String), network: network)
        }
        return try autoreleasepool {
            var s = try look(cg, print: nil).json
            let g = Gray(cg)
            s["start"] = 0.0
            s["end"] = 0.0
            s["sharp"] = r3(g.sharp)
            s["light"] = r3(g.light)
            s["clipped"] = r3(g.clipped)
            return ["segments": [s]]
        }
    }

    /// Extra stills at chosen times, for a closer look or a newer description.
    static func frames(_ q: JSON) async throws -> JSON {
        let side = q["side"] as? Int ?? 512
        guard q["video"] as? Bool ?? true else {
            let cg: CGImage
            if let p = q["path"] as? String {
                guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil),
                    let i = CGImageSourceCreateThumbnailAtIndex(
                        s, 0,
                        [
                            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                            kCGImageSourceThumbnailMaxPixelSize: 1024,
                        ] as CFDictionary)
                else { throw Fail("Unreadable picture") }
                cg = i
            } else {
                cg = try await image(asset(q["id"] as! String), network: q["network"] as? Bool ?? true)
            }
            return ["frames": [["t": 0.0, "jpeg": jpeg(cg, side, 0.75)?.base64EncodedString() ?? ""]]]
        }
        let av: AVAsset
        if let p = q["path"] as? String {
            av = AVURLAsset(url: URL(fileURLWithPath: p))
        } else {
            av = try await avAsset(asset(q["id"] as! String), network: q["network"] as? Bool ?? true)
        }
        let g = AVAssetImageGenerator(asset: av)
        g.appliesPreferredTrackTransform = true
        g.maximumSize = CGSize(width: 1024, height: 1024)
        g.dynamicRangePolicy = .forceSDR
        g.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 10)
        g.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 10)
        var out = [JSON]()
        for t in q["times"] as? [Double] ?? [] {
            if let (cg, at) = try? await g.image(at: CMTime(seconds: t, preferredTimescale: 600)), let d = jpeg(cg, side, 0.75) {
                out.append(["t": r3(at.seconds), "jpeg": d.base64EncodedString()])
            }
        }
        if out.isEmpty { throw Fail("No frames could be read") }
        return ["frames": out]
    }

    /// The same clip 30 times a second but tiny: camera movement, what moves by itself, a 12 by 12 color grid, and where people are.
    /// From this the engine finds the exact moment something appears. Nothing is stored as a picture.
    static func trace(_ q: JSON) async throws -> JSON {
        let av: AVAsset
        if let p = q["path"] as? String {
            av = AVURLAsset(url: URL(fileURLWithPath: p))
        } else {
            av = try await avAsset(asset(q["id"] as! String), network: q["network"] as? Bool ?? true)
        }
        guard let track = try await av.loadTracks(withMediaType: .video).first else { throw Fail("No picture track") }
        let whole = try await av.load(.duration)
        let (size, tf) = try await track.load(.naturalSize, .preferredTransform)
        let from = max(0, q["from"] as? Double ?? 0)
        let to = min(whole.seconds, q["to"] as? Double ?? whole.seconds)
        guard to - from > 0.2 else { throw Fail("Too short") }
        let box = CGRect(origin: .zero, size: size).applying(tf)
        let k = min(1, 480 / max(abs(box.width), abs(box.height)))
        let comp = try await AVMutableVideoComposition.videoComposition(withPropertiesOf: av)
        comp.renderSize = CGSize(width: max(2, (abs(box.width) * k / 2).rounded() * 2), height: max(2, (abs(box.height) * k / 2).rounded() * 2))
        comp.sourceTrackIDForFrameTiming = kCMPersistentTrackID_Invalid
        comp.frameDuration = CMTime(value: 1, timescale: 30)
        comp.colorPrimaries = AVVideoColorPrimaries_ITU_R_709_2
        comp.colorTransferFunction = AVVideoTransferFunction_ITU_R_709_2
        comp.colorYCbCrMatrix = AVVideoYCbCrMatrix_ITU_R_709_2
        let li = AVMutableVideoCompositionLayerInstruction(assetTrack: track)
        li.setTransform(
            tf.concatenating(CGAffineTransform(translationX: -box.minX, y: -box.minY)).concatenating(
                CGAffineTransform(scaleX: comp.renderSize.width / abs(box.width), y: comp.renderSize.height / abs(box.height))), at: .zero)
        let ins = AVMutableVideoCompositionInstruction()
        ins.timeRange = CMTimeRange(start: .zero, duration: whole)
        ins.layerInstructions = [li]
        comp.instructions = [ins]
        let reader = try AVAssetReader(asset: av)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: from, preferredTimescale: 600), duration: CMTime(seconds: to - from, preferredTimescale: 600))
        let out = AVAssetReaderVideoCompositionOutput(
            videoTracks: [track], videoSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        out.videoComposition = comp
        out.alwaysCopiesSampleData = false
        reader.add(out)
        guard reader.startReading() else { throw reader.error ?? Fail("Could not read the video") }
        let ci = CIContext(options: [.cacheIntermediates: false])
        let smiles = CIDetector(ofType: CIDetectorTypeFace, context: ci, options: [CIDetectorAccuracy: CIDetectorAccuracyLow])
        var past = [Gray]()
        var rows = [[Double]]()
        var grid = Data()
        var seen = [[String: Any]]()
        var n = 0
        while let sb = out.copyNextSampleBuffer() {
            try autoreleasepool {
                guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
                let t = CMSampleBufferGetPresentationTimeStamp(sb).seconds
                let im = CIImage(cvPixelBuffer: pb)
                guard let cg = ci.createCGImage(im, from: im.extent) else { return }
                let g = Gray(cg)
                var row = [r3(t), 0, 0, 0, 0, r3(g.light), r3(g.sharp), 1]
                if let l = past.last {
                    var d: Float = 0
                    for i in 0..<l.px.count { d += abs(l.px[i] - g.px[i]) }
                    row[7] = Double((d / Float(l.px.count) * 1000).rounded()) / 1000
                }  // exactly 0 means the picture did not change at all
                if past.count == 3 {  // against a tenth of a second ago
                    let s = [(0, 0), (1, 0), (0, 1), (1, 1)].map { Gray.shift(past[0], g, $0.0, $0.1) }
                    let mx = s.map(\.0).sorted()
                    let my = s.map(\.1).sorted()
                    let dx = (mx[1] + mx[2]) / 2
                    let dy = (my[1] + my[2]) / 2
                    row[1] = r3(dx * 10)
                    row[2] = r3(dy * 10)
                    row[3] = r3(((s[1].0 + s[3].0 - s[0].0 - s[2].0) + (s[2].1 + s[3].1 - s[0].1 - s[1].1)) / 4 * 10)
                    row[4] = r3(Gray.change(past[0], g, dx, dy))
                }
                past.append(g)
                if past.count > 3 { past.removeFirst() }
                rows.append(row)
                var px = [UInt8](repeating: 0, count: 12 * 12 * 4)
                px.withUnsafeMutableBytes { b in
                    let c = CGContext(
                        data: b.baseAddress, width: 12, height: 12, bitsPerComponent: 8, bytesPerRow: 48, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
                    c?.interpolationQuality = .medium
                    c?.draw(cg, in: CGRect(x: 0, y: 0, width: 12, height: 12))
                }
                for i in stride(from: 0, to: px.count, by: 4) { grid.append(contentsOf: px[i..<(i + 3)]) }
                if n % 6 == 0 {  // people five times a second
                    let hu = VNDetectHumanRectanglesRequest()
                    let fa = VNDetectFaceRectanglesRequest()
                    hu.upperBodyOnly = false
                    try VNImageRequestHandler(cgImage: cg).perform([hu, fa])
                    let b = ((hu.results ?? []).map(\.boundingBox)).max { $0.width * $0.height < $1.width * $1.height }
                    let faces = fa.results ?? []
                    var s: [String: Any] = ["t": r3(t), "n": max(hu.results?.count ?? 0, faces.count), "faces": faces.count]
                    if let b { s["box"] = [r3(b.minX), r3(1 - b.maxY), r3(b.width), r3(b.height)] }
                    if faces.contains(where: { $0.boundingBox.height > 0.08 }) {
                        s["smile"] = (smiles?.features(in: im, options: [CIDetectorSmile: true]) ?? []).contains { ($0 as? CIFaceFeature)?.hasSmile == true }
                    }
                    seen.append(s)
                }
                n += 1
            }
        }
        if reader.status == .failed { throw reader.error ?? Fail("The video stopped part way") }
        guard rows.count > 5 else { throw Fail("No frames could be read") }
        return ["rows": rows, "grid": grid.base64EncodedString(), "people": seen, "from": r3(from), "to": r3(to), "duration": r3(whole.seconds)]
    }

    struct Seen {
        var json: JSON
        let print: VNFeaturePrintObservation?
    }

    /// Full look at one frame: labels, words, faces, colors, fingerprint, small preview.
    static func look(_ cg: CGImage, print known: VNFeaturePrintObservation?) throws -> Seen {
        let labels = VNClassifyImageRequest()
        let faces = VNDetectFaceRectanglesRequest()
        let people = VNDetectHumanRectanglesRequest()
        let text = VNRecognizeTextRequest()
        let sal = VNGenerateAttentionBasedSaliencyImageRequest()
        let fp = VNGenerateImageFeaturePrintRequest()
        text.recognitionLevel = .accurate
        text.automaticallyDetectsLanguage = true
        text.minimumTextHeight = 0.025
        let nice = VNCalculateImageAestheticsScoresRequest()
        var reqs: [VNRequest] = [labels, faces, people, text, sal, nice]
        if known == nil { reqs.append(fp) }
        try VNImageRequestHandler(cgImage: cg).perform(reqs)
        var j: JSON = [:]
        var tags = JSON()
        for c in (labels.results ?? []).filter({ $0.confidence >= 0.12 }).prefix(16) { tags[c.identifier] = r3(Double(c.confidence)) }
        j["labels"] = tags
        j["text"] = (text.results ?? []).compactMap { $0.topCandidates(1).first }.filter { $0.confidence >= 0.4 && $0.string.count > 1 }.prefix(20).map(
            \.string
        ).joined(separator: " | ")
        let fr = faces.results ?? []
        j["faces"] = fr.count
        j["people"] = max((people.results ?? []).count, fr.count)
        j["face_size"] = r3(Double(fr.map { $0.boundingBox.height }.max() ?? 0))
        if let b = sal.results?.first?.salientObjects?.reduce(nil as CGRect?, { ($0 ?? $1.boundingBox).union($1.boundingBox) }) {
            j["focus"] = [r3(b.minX), r3(1 - b.maxY), r3(b.width), r3(b.height)]
        }
        j["colors"] = palette(cg)
        if let n = nice.results?.first {
            j["appeal"] = r3(Double(n.overallScore))
            j["utility"] = n.isUtility
        }
        let p = known ?? fp.results?.first
        if let p {
            j["print"] = p.data.base64EncodedString()
            j["print_type"] = p.elementType == .float ? "f4" : "f8"
        }
        j["jpeg"] = jpeg(cg, 512, 0.72)?.base64EncodedString() ?? ""
        j["thumb"] = jpeg(cg, 240, 0.55)?.base64EncodedString() ?? ""
        return Seen(json: j, print: p)
    }

    static func jpeg(_ cg: CGImage, _ side: Int, _ q: Double) -> Data? {
        let s = min(1, Double(side) / Double(max(cg.width, cg.height)))
        let w = max(1, Int(Double(cg.width) * s))
        let h = max(1, Int(Double(cg.height) * s))
        guard
            let c = CGContext(
                data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { return nil }
        c.interpolationQuality = .medium
        c.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return c.makeImage().flatMap { NSBitmapImageRep(cgImage: $0).representation(using: .jpeg, properties: [.compressionFactor: q]) }
    }

    /// Named main colors with their share of the picture.
    static func palette(_ cg: CGImage) -> [[Any]] {
        let n = 40
        var px = [UInt8](repeating: 0, count: n * n * 4)
        px.withUnsafeMutableBytes { b in
            CGContext(
                data: b.baseAddress, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.draw(cg, in: CGRect(x: 0, y: 0, width: n, height: n))
        }
        var count = [String: Int]()
        for i in stride(from: 0, to: px.count, by: 4) {
            let r = Double(px[i]) / 255
            let g = Double(px[i + 1]) / 255
            let b = Double(px[i + 2]) / 255
            let hi = max(r, g, b)
            let lo = min(r, g, b)
            let d = hi - lo
            let s = hi == 0 ? 0 : d / hi
            var h = 0.0
            if d > 0 {
                h = hi == r ? (g - b) / d : hi == g ? 2 + (b - r) / d : 4 + (r - g) / d
                h = (h * 60 + 360).truncatingRemainder(dividingBy: 360)
            }
            let name: String
            if hi < 0.16 {
                name = "black"
            } else if s < 0.14 {
                name = hi > 0.85 ? "white" : "gray"
            } else {
                switch h {
                case ..<16, 340...: name = hi < 0.5 ? "brown" : "red"
                case ..<42: name = hi < 0.6 ? "brown" : "orange"
                case ..<68: name = "yellow"
                case ..<165: name = "green"
                case ..<195: name = "teal"
                case ..<258: name = "blue"
                case ..<292: name = "purple"
                default: name = "pink"
                }
            }
            count[name, default: 0] += 1
        }
        return count.sorted { $0.value > $1.value }.prefix(4).filter { $0.value > n * n / 12 }.map { [$0.key, r3(Double($0.value) / Double(n * n))] }
    }

    /// Tiny gray copy used for sharpness, light and movement.
    struct Gray {
        static let W = 160
        let h: Int
        let px: [Float]
        let sharp, light, clipped: Double
        init(_ cg: CGImage) {
            let W = Gray.W
            let h = max(32, min(320, W * cg.height / max(cg.width, 1)))
            self.h = h
            var raw = [UInt8](repeating: 0, count: W * h)
            raw.withUnsafeMutableBytes { b in
                let c = CGContext(
                    data: b.baseAddress, width: W, height: h, bitsPerComponent: 8, bytesPerRow: W, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)
                c?.interpolationQuality = .medium
                c?.draw(cg, in: CGRect(x: 0, y: 0, width: W, height: h))
            }
            px = raw.map(Float.init)
            var sum = 0.0
            var sq = 0.0
            var clip = 0
            var total = 0.0
            for y in 1..<(h - 1) {
                for x in 1..<(W - 1) {
                    let i = y * W + x
                    let l = Double(4 * px[i] - px[i - 1] - px[i + 1] - px[i - W] - px[i + W])
                    sum += l
                    sq += l * l
                    total += Double(px[i])
                    if raw[i] > 250 || raw[i] < 4 { clip += 1 }
                }
            }
            let n = Double((W - 2) * (h - 2))
            sharp = (sq / n - (sum / n) * (sum / n)).squareRoot()
            light = total / n / 255
            clipped = Double(clip) / n
        }
        /// What still differs after lining two frames up: things moving on their own, not the camera.
        static func change(_ a: Gray, _ b: Gray, _ dx: Double, _ dy: Double) -> Double {
            let sx = Int((dx * Double(W)).rounded())
            let sy = Int((dy * Double(a.h)).rounded())
            var t: Float = 0
            var n: Float = 0
            for y in stride(from: max(0, -sy), to: min(a.h, a.h - sy), by: 2) {
                for x in stride(from: max(0, -sx), to: min(W, W - sx), by: 2) {
                    t += abs(a.px[y * W + x] - b.px[(y + sy) * W + x + sx])
                    n += 1
                }
            }
            return n > 0 ? Double(t / n) / 255 : 0
        }
        /// Shift of one quadrant against the previous frame, from row and column brightness profiles.
        static func shift(_ a: Gray, _ b: Gray, _ qx: Int, _ qy: Int) -> (Double, Double) {
            let hw = W / 2
            let hh = a.h / 2
            let x0 = qx * hw
            let y0 = qy * hh
            func profile(_ g: Gray, _ cols: Bool) -> [Float] {
                var p = [Float](repeating: 0, count: cols ? hw : hh)
                g.px.withUnsafeBufferPointer { s in
                    for y in 0..<hh {
                        let row = (y0 + y) * W + x0
                        for x in 0..<hw { p[cols ? x : y] += s[row + x] }
                    }
                }
                let m = p.reduce(0, +) / Float(p.count)
                return p.map { $0 - m }
            }
            func best(_ p: [Float], _ q: [Float]) -> Double {
                let r = p.count / 3
                var e = [Float](repeating: 0, count: 2 * r + 1)
                for s in -r...r {
                    var t: Float = 0
                    let lo = max(0, -s)
                    let hi = min(p.count, p.count - s)
                    for i in lo..<hi {
                        let d = p[i] - q[i + s]
                        t += d * d
                    }
                    e[s + r] = t / Float(hi - lo)
                }
                let k = e.indices.min { e[$0] < e[$1] }!
                guard k > 0, k < e.count - 1 else { return Double(k - r) }
                let den = e[k - 1] - 2 * e[k] + e[k + 1]
                return Double(k - r) + (den > 0 ? Double((e[k - 1] - e[k + 1]) / (2 * den)) : 0)
            }
            return (best(profile(a, true), profile(b, true)) / Double(W), best(profile(a, false), profile(b, false)) / Double(a.h))
        }
    }

    struct Move { let t, dx, dy, zoom, roll, parallax, act: Double }
    struct Sample {
        let t: Double
        let cg: CGImage
        let gray: Gray
        let print: VNFeaturePrintObservation?
        let people, faces: Int
        let appeal: Double
    }

    static func clip(_ av: AVAsset, wav: String?) async throws -> JSON {
        guard let track = try await av.loadTracks(withMediaType: .video).first else { throw Fail("No picture track") }
        let dur = try await av.load(.duration).seconds
        guard dur > 0.1 else { throw Fail("Empty video") }
        let (size, tf, rate, bits, formats) = try await track.load(
            .naturalSize, .preferredTransform, .nominalFrameRate, .estimatedDataRate, .formatDescriptions)
        let box = CGRect(origin: .zero, size: size).applying(tf)
        let long = max(abs(box.width), abs(box.height))
        let k = min(1, 720 / long)
        var meta: JSON = ["fps_seen": r3(Double(rate)), "seen_w": Int(abs(box.width)), "seen_h": Int(abs(box.height)), "seen_bitrate": Int(bits)]
        if let u = av as? AVURLAsset { meta["seen_file"] = u.url.lastPathComponent }
        if let f = formats.first {
            meta["seen_codec"] = String(decoding: withUnsafeBytes(of: CMFormatDescriptionGetMediaSubType(f).bigEndian) { Array($0) }, as: UTF8.self)
            if let t = CMFormatDescriptionGetExtension(f, extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String { meta["transfer"] = t }
        }
        for m in (try? await av.load(.metadata)) ?? [] {
            guard let key = m.identifier?.rawValue.lowercased(), let v = try? await m.load(.stringValue) else { continue }
            if key.hasSuffix("make") {
                meta["make"] = v
            } else if key.hasSuffix("model") {
                meta["model"] = v
            } else if key.contains("lens") && key.contains("model") {
                meta["lens"] = v
            }
        }
        // The composition turns the clip upright, shrinks it, converts HDR and hands over only 10 frames a second.
        let comp = try await AVMutableVideoComposition.videoComposition(withPropertiesOf: av)
        comp.renderSize = CGSize(width: max(2, (abs(box.width) * k / 2).rounded() * 2), height: max(2, (abs(box.height) * k / 2).rounded() * 2))
        comp.sourceTrackIDForFrameTiming = kCMPersistentTrackID_Invalid  // otherwise every source frame comes through
        comp.frameDuration = CMTime(value: 1, timescale: 10)
        comp.colorPrimaries = AVVideoColorPrimaries_ITU_R_709_2
        comp.colorTransferFunction = AVVideoTransferFunction_ITU_R_709_2
        comp.colorYCbCrMatrix = AVVideoYCbCrMatrix_ITU_R_709_2
        let li = AVMutableVideoCompositionLayerInstruction(assetTrack: track)
        li.setTransform(
            tf.concatenating(CGAffineTransform(translationX: -box.minX, y: -box.minY)).concatenating(
                CGAffineTransform(scaleX: comp.renderSize.width / abs(box.width), y: comp.renderSize.height / abs(box.height))), at: .zero)
        let ins = AVMutableVideoCompositionInstruction()
        ins.timeRange = CMTimeRange(start: .zero, duration: try await av.load(.duration))
        ins.layerInstructions = [li]
        comp.instructions = [ins]

        // Short clips are read through once. Long ones are read as one-second windows.
        let step = min(max(dur / 24, 0.8), 6)
        var windows = [(0.0, dur)]
        if dur > 120 { windows = stride(from: 0, to: dur, by: max(step, dur / 90)).map { ($0, min(1, dur - $0)) } }
        var samples = [Sample]()
        var moves = [Move]()
        var nextSample = 0.0
        let ci = CIContext(options: [.cacheIntermediates: false])
        for (at, len) in windows where len > 0.15 {
            let reader = try AVAssetReader(asset: av)
            reader.timeRange = CMTimeRange(start: CMTime(seconds: at, preferredTimescale: 600), duration: CMTime(seconds: len, preferredTimescale: 600))
            let out = AVAssetReaderVideoCompositionOutput(
                videoTracks: [track], videoSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
            out.videoComposition = comp
            out.alwaysCopiesSampleData = false
            reader.add(out)
            guard reader.startReading() else { throw reader.error ?? Fail("Could not read the video") }
            var last: Gray?
            while let sb = out.copyNextSampleBuffer() {
                try autoreleasepool {
                    guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
                    let t = CMSampleBufferGetPresentationTimeStamp(sb).seconds
                    let im = CIImage(cvPixelBuffer: pb)
                    guard let cg = ci.createCGImage(im, from: im.extent) else { return }
                    let g = Gray(cg)
                    if let a = last {
                        let q = [(0, 0), (1, 0), (0, 1), (1, 1)].map { Gray.shift(a, g, $0.0, $0.1) }
                        let mx = q.map(\.0).sorted()
                        let my = q.map(\.1).sorted()
                        let gx = (mx[1] + mx[2]) / 2
                        let gy = (my[1] + my[2]) / 2
                        moves.append(
                            Move(
                                t: t, dx: gx, dy: gy,
                                zoom: ((q[1].0 + q[3].0 - q[0].0 - q[2].0) + (q[2].1 + q[3].1 - q[0].1 - q[1].1)) / 4,
                                roll: ((q[1].1 + q[3].1 - q[0].1 - q[2].1) - (q[2].0 + q[3].0 - q[0].0 - q[1].0)) / 4,
                                parallax: (mx[3] - mx[0]) + (my[3] - my[0]), act: Gray.change(a, g, gx, gy)))
                    }
                    last = g
                    if t + 0.001 >= nextSample {
                        let fp = VNGenerateImageFeaturePrintRequest()
                        let hu = VNDetectHumanRectanglesRequest()
                        let fa = VNDetectFaceRectanglesRequest()
                        let ni = VNCalculateImageAestheticsScoresRequest()
                        try VNImageRequestHandler(cgImage: cg).perform([fp, hu, fa, ni])
                        samples.append(
                            Sample(
                                t: t, cg: cg, gray: g, print: fp.results?.first, people: max(hu.results?.count ?? 0, fa.results?.count ?? 0),
                                faces: fa.results?.count ?? 0, appeal: Double(ni.results?.first?.overallScore ?? 0)))
                        nextSample = t + step
                    }
                }
            }
            if reader.status == .failed { throw reader.error ?? Fail("The video stopped part way") }
        }
        guard !samples.isEmpty else { throw Fail("No frames could be read") }

        // A new segment starts when the picture has clearly changed from where the segment began.
        func far(_ a: Sample, _ b: Sample) -> Double {
            var d: Float = 0
            if let p = a.print, let q = b.print { try? p.computeDistance(&d, to: q) }
            return Double(d)
        }
        var groups = [[samples[0]]]
        for s in samples.dropFirst() {
            let g = groups.last!
            let jump = far(g.last!, s)
            let drift = far(g[0], s)
            let len = s.t - g[0].t
            if len >= 1.5 && (jump > 0.75 || (len >= 4 && drift > 0.85) || len > 25) { groups.append([s]) } else { groups[groups.count - 1].append(s) }
        }
        var segs = [JSON]()
        for (i, g) in groups.enumerated() {
            let start = i == 0 ? 0 : g[0].t
            let end = i + 1 < groups.count ? groups[i + 1][0].t : dur
            let inner = g.count > 2 ? Array(g.dropFirst().dropLast()) : g
            let key = inner.max { score($0.gray) < score($1.gray) }!
            try autoreleasepool {
                var j = try look(key.cg, print: key.print).json
                j["start"] = r3(start)
                j["end"] = r3(end)
                j["key_time"] = r3(key.t)
                j["sharp"] = r3(g.map(\.gray.sharp).reduce(0, +) / Double(g.count))
                j["light"] = r3(g.map(\.gray.light).reduce(0, +) / Double(g.count))
                j["clipped"] = r3(g.map(\.gray.clipped).reduce(0, +) / Double(g.count))
                let mine = moves.filter { $0.t >= start && $0.t <= end }
                j.merge(motion(mine)) { _, b in b }
                // Second-by-second measurements. Best moments are found from these without another look at the video.
                j["line"] = g.map { s -> [Any] in
                    let near = mine.filter { abs($0.t - s.t) <= max(0.5, step / 2) }
                    let m = motion(near)
                    return [
                        r3(s.t), r3(s.gray.sharp), r3(s.gray.light), r3(s.gray.clipped), s.people, s.faces, r3(s.appeal), m["speed"] ?? 0.0, m["shake"] ?? 0.0,
                        r3(near.map(\.act).reduce(0, +) / Double(max(1, near.count))), r3(far(g[0], s)),
                    ]
                }
                j["step"] = r3(step)
                j["frames"] = pick(g, key, len: end - start, act: mine.map(\.act).reduce(0, +) / Double(max(1, mine.count)), far: far).compactMap { s in
                    jpeg(s.cg, 512, 0.72).map { ["t": r3(s.t), "jpeg": $0.base64EncodedString()] }
                }
                segs.append(j)
            }
        }
        var ans: JSON = ["segments": segs, "meta": meta, "duration": r3(dur)]
        if let a = try await av.loadTracks(withMediaType: .audio).first { ans["audio"] = (try? sound(av, a, wav)) ?? ["error": "unreadable"] }
        return ans
    }

    /// One frame for a still scene. More only when the picture, or the people in it, clearly change.
    static func pick(_ g: [Sample], _ key: Sample, len: Double, act: Double, far: (Sample, Sample) -> Double) -> [Sample] {
        let people = g.contains { $0.people > 0 }
        let spread = g.map { far(key, $0) }.max() ?? 0
        guard g.count > 1, len >= 1.5, spread > 0.38 || (people && (spread > 0.2 || act > 0.02)) else { return [key] }
        let most = people ? min(5, 2 + Int(len / 2.5)) : min(4, 2 + Int(len / 6))
        var got = [g[0], g[g.count - 1]]
        while got.count < most {
            // farthest from everything chosen so far, in looks and in time
            var next = (g[0], -1.0)
            for s in g {
                let d: Double = got.map { (o: Sample) -> Double in far(o, s) + abs(o.t - s.t) / len * 0.35 }.min()!
                if d > next.1 { next = (s, d) }
            }
            if next.1 < (people ? 0.15 : 0.3) { break }
            got.append(next.0)
        }
        return got.sorted { $0.t < $1.t }
    }

    static func score(_ g: Gray) -> Double { g.sharp * (1 - min(1, abs(g.light - 0.5))) * (1 - g.clipped) }

    /// Speeds are in frame-widths per second. Shake is what is left after smoothing the path.
    static func motion(_ m: [Move]) -> JSON {
        guard m.count >= 3 else { return ["motion": "unknown"] }
        func smooth(_ v: [Double]) -> [Double] {
            v.indices.map { i in
                let a = v[max(0, i - 3)...min(v.count - 1, i + 3)]
                return a.reduce(0, +) / Double(a.count)
            }
        }
        func rms(_ v: [Double]) -> Double { (v.map { $0 * $0 }.reduce(0, +) / Double(v.count)).squareRoot() }
        func mean(_ v: [Double]) -> Double { v.reduce(0, +) / Double(v.count) }
        let dx = m.map(\.dx)
        let dy = m.map(\.dy)
        let sx = smooth(dx)
        let sy = smooth(dy)
        let shake = (rms(zip(dx, sx).map { $0 - $1 }) + rms(zip(dy, sy).map { $0 - $1 })) * 10
        let px = mean(dx) * 10
        let py = mean(dy) * 10
        let zoom = mean(m.map(\.zoom)) * 10
        let roll = mean(m.map(\.roll)) * 10
        let par = mean(m.map(\.parallax)) * 10
        let speed = mean(zip(sx, sy).map { ($0 * $0 + $1 * $1).squareRoot() }) * 10 + abs(zoom)
        let steady = abs(px) + abs(py) + abs(zoom)
        var kind = "static"
        var sure = 0.7
        if speed < 0.035 && shake < 0.03 {
            kind = "static"
            sure = 0.85
        } else if steady < 0.05 || steady < speed * 0.35 {
            kind = "handheld"
        } else if abs(zoom) > max(abs(px), abs(py)) {
            kind = zoom > 0 ? "push in" : "pull out"
            sure = 0.5
        } else if abs(px) >= abs(py) {
            kind = par > abs(px) * 1.6 ? "tracking or orbit" : (px > 0 ? "pan left" : "pan right")
            sure = kind.hasPrefix("tr") ? 0.4 : 0.65
        } else {
            kind = py > 0 ? "tilt up" : "tilt down"
            sure = 0.6
        }
        return ["motion": kind, "motion_conf": sure, "speed": r3(speed), "shake": r3(shake), "zoom": r3(zoom), "roll": r3(roll)]
    }

    // MARK: Sound

    final class Heard: NSObject, SNResultsObserving {
        var windows = [(Double, [(String, Double)])]()
        func request(_ r: SNRequest, didProduce result: SNResult) {
            guard let c = result as? SNClassificationResult else { return }
            windows.append((c.timeRange.start.seconds, c.classifications.prefix(6).filter { $0.confidence > 0.3 }.map { ($0.identifier, $0.confidence) }))
        }
    }

    static func sound(_ av: AVAsset, _ track: AVAssetTrack, _ wav: String?) throws -> JSON {
        let reader = try AVAssetReader(asset: av)
        let out = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false,
            ])
        reader.add(out)
        guard reader.startReading() else { throw Fail("No sound") }
        let fmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
        let an = SNAudioStreamAnalyzer(format: fmt)
        let heard = Heard()
        let req = try SNClassifySoundRequest(classifierIdentifier: .version1)
        req.windowDuration = CMTime(seconds: 1.5, preferredTimescale: 16000)
        req.overlapFactor = 0.25
        try an.add(req, withObserver: heard)
        var pcm = Data()
        var pos: AVAudioFramePosition = 0
        var levels = [Double]()
        var clipped = 0
        while let sb = out.copyNextSampleBuffer(), let bb = CMSampleBufferGetDataBuffer(sb) {
            autoreleasepool {
                let n = CMBlockBufferGetDataLength(bb)
                var d = Data(count: n)
                d.withUnsafeMutableBytes { _ = CMBlockBufferCopyDataBytes(bb, atOffset: 0, dataLength: n, destination: $0.baseAddress!) }
                guard n >= 2, let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(n / 2)) else { return }
                buf.frameLength = AVAudioFrameCount(n / 2)
                d.withUnsafeBytes { s in
                    memcpy(buf.int16ChannelData![0], s.baseAddress!, n)
                    let v = s.bindMemory(to: Int16.self)
                    var i = 0
                    while i < v.count {
                        let e = min(i + 1600, v.count)
                        var q = 0.0
                        for k in i..<e {
                            let x = Double(v[k]) / 32768
                            q += x * x
                            if abs(x) > 0.99 { clipped += 1 }
                        }
                        levels.append(10 * log10(q / Double(e - i) + 1e-10))
                        i = e
                    }
                }
                an.analyze(buf, atAudioFramePosition: pos)
                pos += AVAudioFramePosition(n / 2)
                if wav != nil { pcm.append(d) }
            }
        }
        an.completeAnalysis()
        guard !levels.isEmpty else { return ["silent": true] }
        let sorted = levels.sorted()
        let loud = sorted[Int(Double(sorted.count - 1) * 0.95)]
        let floor = sorted[Int(Double(sorted.count - 1) * 0.1)]
        func level(_ t: Double) -> Double {
            let a = min(levels.count - 1, Int(t * 10))
            let b = min(levels.count, a + 15)
            var sum = 0.0
            for i in a..<b { sum += pow(10, levels[i] / 10) }
            return 10 * log10(sum / Double(b - a))
        }
        var best = JSON()
        var events = [[Any]]()
        var speech = 0.0
        for (t, cs) in heard.windows {
            for (name, c) in cs {
                if c > (best[name] as? Double ?? 0) { best[name] = r3(c) }
                events.append([r3(t), name, r3(c), r3(level(max(0, t)))])
                if name == "speech", c > 0.45 { speech += 1.1 }
            }
        }
        var a: JSON = [
            "classes": best, "events": events, "loud_db": r3(loud), "floor_db": r3(floor), "silent": loud < -55, "speech_seconds": r3(speech),
            "clipping": r3(Double(clipped) / Double(max(1, pos))),
        ]
        if let wav, loud >= -55 {  // a separate detector then decides whether anyone is talking
            var h = Data()
            func u32(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { h.append(contentsOf: $0) } }
            func u16(_ v: Int) { withUnsafeBytes(of: UInt16(v).littleEndian) { h.append(contentsOf: $0) } }
            h.append(Data("RIFF".utf8))
            u32(36 + pcm.count)
            h.append(Data("WAVEfmt ".utf8))
            u32(16)
            u16(1)
            u16(1)
            u32(16000)
            u32(32000)
            u16(2)
            u16(16)
            h.append(Data("data".utf8))
            u32(pcm.count)
            try (h + pcm).write(to: URL(fileURLWithPath: wav))
            a["wav"] = wav
        }
        return a
    }
}
