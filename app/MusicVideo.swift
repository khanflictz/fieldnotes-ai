// The Music Video page: one short form, the song with its shots, and the shot list.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct Sync: Decodable {
    let music, visual: String
    let at, confidence, plus_minus: Double
}
struct Shot: Decodable, Identifiable {
    let n, id: Int
    let start, end: Double
    let description, place, section, why: String
    let sync: Sync?
    let locked: Bool
    let review: String?
}
struct SongPart: Decodable {
    let start, end, energy: Double
    let name: String
}
struct Peak: Decodable { let time: Double }
struct Song: Decodable {
    let seconds: Double
    let wave: [Double]
    let sections: [SongPart]
    let climaxes, drops: [Peak]
}
struct Checked: Decodable {
    let ok: Bool
    let problems, warnings: [String]
    let seconds: Double
}
struct Setup: Decodable { let music_start, duration: Double }
struct Plan: Decodable {
    let project, note: String
    let version: Int
    let shots: [Shot]
    let music: Song
    let check: Checked
    let notes: [String]
    let settings: Setup
}
struct Work: Decodable {
    let job, state, message: String
    let folder: String?
}
struct Made: Decodable {
    struct One: Decodable, Identifiable {
        let project: String
        let latest: Int
        var id: String { project }
    }
    let sequences: [One]
}

struct MusicVideo: View {
    @EnvironmentObject var m: Model
    @AppStorage("mv.name") var name = ""
    @AppStorage("mv.about") var about = ""
    @AppStorage("mv.place") var place = ""
    @AppStorage("mv.song") var song = ""
    @AppStorage("mv.length") var length = ""
    @AppStorage("mv.from") var from = ""
    @AppStorage("mv.shape") var shape = "9:16"
    @AppStorage("mv.style") var style = "cinematic_travel"
    @State var plan: Plan?
    @State var made = [Made.One]()
    @State var busy = ""
    @State var note = ""
    @State var folder: String?
    static let styles = [
        ("cinematic_travel", "Cinematic Travel"), ("emotional_documentary", "Emotional Documentary"), ("high_energy", "High Energy"),
        ("luxury_travel", "Luxury Travel"), ("personal_vlog", "Personal Vlog"), ("atmospheric", "Atmospheric"), ("adventure", "Adventure"),
    ]
    static let audio = ["mp3", "m4a", "aac", "wav", "aif", "aiff", "flac", "ogg", "opus", "caf", "wma", "mp4", "mov"].compactMap {
        UTType(filenameExtension: $0)
    }
    func clock(_ s: Double) -> String { String(format: "%d:%04.1f", Int(s) / 60, s.truncatingRemainder(dividingBy: 60)) }
    /// "0:45", "45" or empty.
    func seconds(_ t: String) -> Double? {
        let p = t.split(separator: ":").map { Double($0.trimmingCharacters(in: .whitespaces)) }
        return p.isEmpty || p.contains { $0 == nil } ? nil : p.reduce(0) { $0 * 60 + $1! }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                    GridRow {
                        Text("Project name")
                        TextField("My travel video", text: $name).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        Text("Music")
                        HStack {
                            Text(song.isEmpty ? "No file chosen" : (song as NSString).lastPathComponent).foregroundStyle(song.isEmpty ? .secondary : .primary)
                                .lineLimit(1).truncationMode(.middle)
                            Spacer()
                            Button("Choose…", action: pick)
                        }
                    }
                    GridRow {
                        Text("Place")
                        TextField("City or country", text: $place).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        Text("What to show")
                        TextField("Optional. Example: start with mountains, people in the middle, end at sunset", text: $about).textFieldStyle(.roundedBorder)
                    }
                    GridRow {
                        Text("Length")
                        HStack(spacing: 14) {
                            TextField("Whole song", text: $length).textFieldStyle(.roundedBorder).frame(width: 100).help("For example 0:45")
                            Text("from")
                            TextField("Best part", text: $from).textFieldStyle(.roundedBorder).frame(width: 90).help(
                                "Where in the song to start, for example 0:20")
                            Picker("Shape", selection: $shape) {
                                Text("Tall").tag("9:16")
                                Text("Wide").tag("16:9")
                                Text("Square").tag("1:1")
                                Text("4:5").tag("4:5")
                            }.fixedSize()
                            Picker("Style", selection: $style) { ForEach(Self.styles, id: \.0) { Text($0.1).tag($0.0) } }.fixedSize()
                            Spacer()
                        }
                    }
                }.disabled(!busy.isEmpty)
                HStack {
                    Button(action: generate) { Text("Generate").font(.headline).padding(.horizontal, 14).padding(.vertical, 5) }.buttonStyle(.borderedProminent)
                        .disabled(!busy.isEmpty || name.trimmingCharacters(in: .whitespaces).isEmpty || song.isEmpty)
                    if !busy.isEmpty {
                        ProgressView().controlSize(.small)
                        Text(busy).foregroundStyle(.secondary)
                    } else {
                        Text(note).foregroundStyle(.secondary).textSelection(.enabled)
                    }
                    Spacer()
                    if !made.isEmpty {
                        Menu("Open earlier") { ForEach(made) { x in Button("\(x.project) (version \(x.latest))") { Task { await open(x.project, nil) } } } }
                            .fixedSize().disabled(!busy.isEmpty)
                    }
                }
                if let p = plan {
                    Divider()
                    sheet(p)
                } else {
                    Text("Only videos are used. The music file stays on this Mac.").font(.callout).foregroundStyle(.secondary)
                }
            }.padding(24)
        }.task {
            await list()
            if Model.practice != nil, plan == nil, let x = made.first { await open(x.project, nil) }  // a demo starts with something to look at
        }
    }

    @ViewBuilder func sheet(_ p: Plan) -> some View {
        HStack {
            Text(p.project).font(.title3.bold())
            Picker("", selection: Binding(get: { p.version }, set: { v in Task { await open(p.project, v) } })) {
                ForEach(1...max(p.version, made.first { $0.project == p.project }?.latest ?? 1), id: \.self) { Text("Version \($0)").tag($0) }
            }.labelsHidden().fixedSize()
            Text("\(p.shots.count) shots, \(clock(p.check.seconds))").foregroundStyle(.secondary)
            Spacer()
            if let f = folder { Button("Show files") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: f)]) } }
            Button("Make Resolve timeline") { run("/sequence/export", ["project": p.project, "version": p.version], reload: nil) }.buttonStyle(
                .borderedProminent
            ).disabled(!p.check.ok)
        }.disabled(!busy.isEmpty)
        Waves(p: p).frame(height: 120)
        ForEach(p.check.problems + p.check.warnings + p.notes, id: \.self) { Label($0, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary) }
        ForEach(p.shots) { s in
            HStack(alignment: .top, spacing: 12) {
                Small(id: s.id).frame(width: 54, height: 72)
                VStack(alignment: .leading, spacing: 3) {
                    Text("\(s.n).  \(clock(s.start)) to \(clock(s.end))  ·  \(s.section)  ·  \(s.place)").font(.caption.monospacedDigit()).foregroundStyle(
                        .secondary)
                    Text(s.description).lineLimit(2)
                    if let y = s.sync {
                        Label(
                            "\(y.visual.replacingOccurrences(of: "_", with: " ").capitalized) on the \(y.music) at \(clock(y.at)), about \(Int(y.confidence * 100))% sure",
                            systemImage: "music.note"
                        ).font(.caption).foregroundStyle(Color.accentColor)
                    }
                    if let r = s.review { Text(r).font(.caption).foregroundStyle(.orange) }
                }.help(s.why)
                Spacer()
                Button {
                    run("/sequence/revise", ["project": p.project, "version": p.version, s.locked ? "unlock" : "lock": [s.n]], reload: p.project)
                } label: {
                    Image(systemName: s.locked ? "lock.fill" : "lock.open")
                }.help(s.locked ? "Unlock this shot" : "Keep this shot").accessibilityLabel(s.locked ? "Unlock shot \(s.n)" : "Lock shot \(s.n)")
                Button("Replace") { run("/sequence/revise", ["project": p.project, "version": p.version, "replace": [s.n]], reload: p.project) }.disabled(
                    s.locked)
            }.disabled(!busy.isEmpty)
            Divider()
        }
    }

    func pick() {
        let p = NSOpenPanel()
        p.allowedContentTypes = Self.audio
        p.prompt = "Use this song"
        if p.runModal() == .OK, let u = p.url { song = u.path }
    }
    func list() async { if let a: Made = try? await m.call("/sequences") { made = a.sequences } }
    func open(_ p: String, _ v: Int?) async {
        do {
            plan = try await m.call(
                "/sequence",
                query: [.init(name: "project", value: p), .init(name: "full", value: "1")] + (v.map { [.init(name: "version", value: "\($0)")] } ?? []))
            folder = nil
            name = p
            await list()
        } catch { note = error.localizedDescription }
    }
    func generate() {
        var b: [String: Any] = ["project": name, "music": song, "aspect": shape, "style": style, "brief": about, "place": place]
        for (t, k, what) in [(length, "duration", "length"), (from, "music_start", "start")] where !t.isEmpty {
            guard let x = seconds(t) else {
                note = "Write the \(what) like 0:45"
                return
            }
            b[k] = x
        }
        run("/sequence", b, reload: name)
    }
    /// Starts a job, follows it, and shows the result.
    func run(_ path: String, _ body: [String: Any], reload: String?) {
        busy = "Starting"
        note = ""
        Task {
            defer { busy = "" }
            do {
                var w: Work = try await m.call(path, body)
                while w.state == "working" {
                    busy = w.message
                    try await Task.sleep(for: .milliseconds(500))
                    w = try await m.call("/job/" + w.job)
                }
                if w.state == "failed" {
                    note = w.message
                    return
                }
                if let r = reload {
                    await list()
                    await open(r, nil)
                } else {
                    folder = w.folder
                    note = "Ready. In Resolve choose File > Import > Timeline."
                }
            } catch { note = error.localizedDescription }
        }
    }
}

struct Small: View {
    @EnvironmentObject var m: Model
    let id: Int
    @State var img: NSImage?
    var body: some View {
        ZStack {
            Color.gray.opacity(0.15)
            if let img { Image(nsImage: img).resizable().scaledToFill() }
        }.frame(width: 54, height: 72).clipShape(RoundedRectangle(cornerRadius: 4)).task(id: id) { img = await m.thumb(id) }
    }
}

/// The chosen part of the song, with its sections, peaks and shots.
struct Waves: View {
    let p: Plan
    var body: some View {
        Canvas { g, z in
            let r0 = p.settings.music_start
            let d = max(p.settings.duration, 1)
            let w = p.music.wave
            let x = { (t: Double) in z.width * (t - r0) / d }
            let top = 18.0
            let mid = 56.0
            for (i, s) in p.music.sections.enumerated() where s.end > r0 && s.start < r0 + d {
                let a = max(0, x(s.start))
                let b = min(z.width, x(s.end))
                g.fill(Path(CGRect(x: a, y: 0, width: b - a, height: 92)), with: .color(.accentColor.opacity(i % 2 == 0 ? 0.07 : 0.14)))
                if b - a > 50 { g.draw(Text(s.name).font(.caption2).foregroundStyle(.secondary), at: CGPoint(x: a + 5, y: 8), anchor: .leading) }
            }
            var line = Path()
            let per = p.music.seconds / Double(max(1, w.count))
            for (i, v) in w.enumerated() {
                let q = x(Double(i) * per)
                if q >= 0 && q <= z.width {
                    let h = max(0.5, v * (92 - top) / 2)
                    line.move(to: .init(x: q, y: mid - h))
                    line.addLine(to: .init(x: q, y: mid + h))
                }
            }
            g.stroke(line, with: .color(.secondary.opacity(0.7)), lineWidth: max(1, z.width * per / d * 0.6))
            for c in p.music.climaxes + p.music.drops where c.time > r0 && c.time < r0 + d {
                var l = Path()
                l.move(to: .init(x: x(c.time), y: top))
                l.addLine(to: .init(x: x(c.time), y: 92))
                g.stroke(l, with: .color(.red), lineWidth: 2)
            }
            for s in p.shots {
                let a = z.width * s.start / d
                let b = z.width * s.end / d
                g.fill(
                    Path(roundedRect: CGRect(x: a + 1, y: 97, width: max(1, b - a - 2), height: 20), cornerRadius: 3),
                    with: .color(s.sync != nil ? .accentColor : .gray.opacity(0.45)))
                if b - a > 16 { g.draw(Text("\(s.n)").font(.caption2).foregroundStyle(s.sync != nil ? .white : .primary), at: CGPoint(x: (a + b) / 2, y: 107)) }
            }
        }.accessibilityLabel("The song with \(p.shots.count) shots. Red lines are the big musical moments. Colored shots land on the music.")
    }
}
