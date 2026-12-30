// The window. It only shows what the local service reports and passes on button presses.
import AppKit
import Photos
import SwiftUI

@main struct Entry {
    static func main() {  // not async: the window must own the main thread
        guard CommandLine.arguments.contains("--worker") else {
            FieldnotesApp.main()
            return
        }
        Task.detached {
            await Worker.main()
            exit(0)
        }
        dispatchMain()
    }
}

struct FieldnotesApp: App {
    @NSApplicationDelegateAdaptor(Delegate.self) var delegate
    @StateObject var m = Model.shared
    var body: some Scene {
        Window("Fieldnotes", id: "main") { Home().environmentObject(m).frame(minWidth: 860, minHeight: 620) }
            .commands { CommandGroup(replacing: .newItem) {} }
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ n: Notification) { Model.shared.boot() }
    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ n: Notification) { Model.shared.service?.terminate() }
}

struct Source: Decodable, Identifiable {
    let id: Int
    let kind, name, path: String
    let online, items: Int
}
struct Prefs: Decodable {
    let date_from, date_to, only_country: String
    let limit_dates, include_photos, use_icloud: Bool
    let temp_limit_gb, min_free_gb: Int
    let projects_dir: String
}
struct Status: Decodable {
    let state, stage, message: String
    let discovered, in_scope, cataloged, waiting, failed, retrying, basic, deep, db_bytes, tmp_bytes: Int
    let free_gb: Double
    let per_minute: Double?
    let eta_seconds: Int?
    let sources: [Source]
    let settings: Prefs
}
struct Card: Decodable, Identifiable {
    let id, asset: Int
    let kind, description: String
    let date, place, motion, daytime, speech, status: String?
    let start, end, quality, cinematic, confidence: Double?
    let moods: [String]?
}
struct Fact: Identifiable {
    let id = UUID()
    let title: String
    let lines: [String]
}
struct Found: Decodable {
    let matches: Int?
    let results: [Card]
    let note: String?
}

@MainActor final class Model: ObservableObject {
    static let shared = Model()
    @Published var status: Status?
    @Published var problem: String?
    @Published var cards = [Card]()
    @Published var found = ""
    @Published var searching = false
    var service: Process?
    var misses = 0
    // "--test-data <folder>" opens a separate practice catalog, used only for checking the window.
    static let practice: String? = CommandLine.arguments.firstIndex(of: "--test-data").flatMap {
        CommandLine.arguments.indices.contains($0 + 1) ? CommandLine.arguments[$0 + 1] : nil
    }
    let data =
        practice.map { URL(fileURLWithPath: $0) }
        ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/FieldnotesAI")
    var port: Int { Model.practice == nil ? 8775 : 8798 }

    func boot() {
        NSApp.activate(ignoringOtherApps: true)
        let res = Bundle.main.resourceURL!
        guard let py = ["/opt/homebrew/bin/python3.12", "/usr/local/bin/python3.12"].first(where: FileManager.default.isExecutableFile) else {
            problem = "Python 3.12 is missing. In Terminal run: brew install python@3.12"
            return
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: py)
        p.arguments = ["-B", res.appendingPathComponent("engine/server.py").path, "--app"]
        p.environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("FIELDNOTES_") }.merging([
            "PYTHONPATH": res.appendingPathComponent("lib").path, "PYTHONNOUSERSITE": "1",
        ]) { _, b in b }
        if let d = Model.practice {
            p.environment!["FIELDNOTES_DATA"] = d
            p.environment!["FIELDNOTES_PORT"] = "8798"
        }
        try? FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
        let log = data.appendingPathComponent("service.log")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        if let h = try? FileHandle(forWritingTo: log) {
            p.standardError = h
            p.standardOutput = h
        }
        do {
            try p.run()
            service = p
        } catch {
            problem = error.localizedDescription
            return
        }
        Task {
            while !Task.isCancelled {
                await refresh()
                try? await Task.sleep(for: .seconds(status?.state == "running" ? 1.5 : 4))
            }
        }
    }

    func call<T: Decodable>(_ path: String, _ body: [String: Any]? = nil, query: [URLQueryItem] = []) async throws -> T {
        var c = URLComponents(string: "http://127.0.0.1:\(port)\(path)")!
        if !query.isEmpty { c.queryItems = query }
        var r = URLRequest(url: c.url!)
        r.timeoutInterval = 60
        r.setValue(
            "Bearer "
                + ((try? String(contentsOf: data.appendingPathComponent("api-token"), encoding: .utf8)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
            forHTTPHeaderField: "Authorization")
        if let body {
            r.httpMethod = "POST"
            r.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (d, a) = try await URLSession.shared.data(for: r)
        if (a as? HTTPURLResponse)?.statusCode != 200 {
            throw Fail(((try? JSONSerialization.jsonObject(with: d)) as? JSON)?["error"] as? String ?? "Something went wrong")
        }
        return try JSONDecoder().decode(T.self, from: d)
    }
    struct Any_: Decodable { let file: String? }

    func refresh() async {
        do {
            status = try await call("/status")
            if misses > 3 { problem = nil }
            misses = 0
        } catch {
            misses += 1  // the first few tries can be early, while the service is still waking up
            if misses > 3 && service?.isRunning == true { problem = "Can't read the catalog: \(error.localizedDescription)" }
            if service?.isRunning == false { problem = "The Fieldnotes service stopped. Quit and open the app again. Details are in service.log." }
        }
    }
    func act(_ path: String, _ body: [String: Any] = [:]) {
        Task {
            do {
                let a: Any_ = try await call(path, body)
                problem = nil
                if let f = a.file { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: f)]) }
            } catch { problem = error.localizedDescription }
            await refresh()
        }
    }
    func update(limit: Int? = nil) {
        Task {
            let s = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
            if s != .authorized && s != .limited {
                problem = "Fieldnotes can't see Photos yet. Open System Settings > Privacy & Security > Photos, then turn on Fieldnotes."
                if (status?.sources.count ?? 0) < 2 { return }
            } else {
                problem = nil
            }
            act("/run", limit.map { ["limit": $0] } ?? [:])
        }
    }
    func search(_ q: String, _ f: [String: String]) {
        searching = true
        Task {
            defer { searching = false }
            do {
                let r: Found = try await call(
                    "/search",
                    query: [URLQueryItem(name: "q", value: q), URLQueryItem(name: "limit", value: "48")]
                        + f.filter { !$0.value.isEmpty }.map { URLQueryItem(name: $0.key, value: $0.value) })
                cards = r.results
                found = r.note ?? "\(r.matches ?? 0) matches" + ((r.matches ?? 0) > cards.count ? ", best \(cards.count) shown" : "")
            } catch {
                found = error.localizedDescription
                cards = []
            }
        }
    }
    func clock(_ s: Double) -> String { String(format: "%d:%04.1f", Int(s) / 60, s.truncatingRemainder(dividingBy: 60)) }
    /// Everything known about one clip, as short titled lists.
    func facts(_ id: Int) async throws -> [Fact] {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/clip/\(id)")!)
        r.setValue(
            "Bearer "
                + ((try? String(contentsOf: data.appendingPathComponent("api-token"), encoding: .utf8)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
            forHTTPHeaderField: "Authorization")
        guard let j = (try JSONSerialization.jsonObject(with: await URLSession.shared.data(for: r).0)) as? JSON else { return [] }
        func text(_ k: String, _ from: JSON? = nil) -> String? { ((from ?? j)[k] as? String).flatMap { $0.isEmpty ? nil : $0 } }
        func num(_ k: String, _ from: JSON? = nil) -> Double? { ((from ?? j)[k] as? NSNumber)?.doubleValue }
        func words(_ k: String) -> String? {
            (j[k] as? [String]).map { $0.map { $0.replacingOccurrences(of: "_", with: " ") }.joined(separator: ", ") }.flatMap { $0.isEmpty ? nil : $0 }
        }
        func score(_ x: Double) -> String { "\(Int((x * 100).rounded())) of 100" }
        func add(_ t: String, _ l: [String?]) {
            let k = l.compactMap { $0 }
            if !k.isEmpty { out.append(Fact(title: t, lines: k)) }
        }
        var out = [Fact]()
        let scenes = j["scenes"] as? [JSON] ?? []
        let me = scenes.first { ($0["id"] as? Int) == id }
        let tech = j["technical"] as? JSON ?? [:]
        let sound = j["sound"] as? JSON ?? [:]
        let steps = ((me?["closer_look"] as? JSON)?["steps"] as? [JSON] ?? []).map {
            "\(clock(num("start", $0) ?? 0)) to \(clock(num("end", $0) ?? 0)): \(text("what", $0) ?? "")"
        }
        add("What happens", [text("description"), text("action")] + steps)
        add(
            "Best moments",
            (j["moments"] as? [JSON] ?? []).map {
                "\(clock(num("start", $0) ?? 0)) to \(clock(num("end", $0) ?? 0)): \((text("kind", $0) ?? "").replacingOccurrences(of: "_", with: " ")). \(text("why", $0) ?? "")"
            })
        add("Where and when", [text("place"), text("date")])
        add(
            "Technical quality (measured)",
            [
                num("quality").map(score),
                [num("width", tech).map { "\(Int($0))" }, num("height", tech).map { "\(Int($0))" }].compactMap { $0 }.joined(separator: " x "),
                num("fps", tech).map { "\($0) frames a second" }, text("camera", tech),
            ].filter { $0 != "" })
        add(
            "Creative potential (AI guess)",
            [
                num("cinematic").map { "Cinematic: " + score($0) }, num("emotion").map { "Feeling: " + score($0) }, words("moods"),
                words("roles").map { "Good for: " + $0 },
            ])
        add(
            "Speech",
            (j["speech"] as? [JSON] ?? []).map { "\(clock(num("start", $0) ?? 0)): \(text("english", $0) ?? text("text", $0) ?? "")" }
                + (j["speech_not_trusted"] as? [JSON] ?? []).prefix(4).map { "Not sure: \(text("english", $0) ?? text("text", $0) ?? "")" })
        add(
            "Sounds",
            (sound["heard"] as? [[Any]] ?? []).prefix(6).map {
                "\($0[0]), \(clock(($0[1] as? NSNumber)?.doubleValue ?? 0)) to \(clock(($0[2] as? NSNumber)?.doubleValue ?? 0))"
            })
        add("Camera", [text("motion"), me.flatMap { text("shot", $0) }.map { $0 + " shot" }])
        add("Related footage", ((j["related"] as? JSON)?["takes"] as? [JSON] ?? []).map { text("description", $0) ?? "" })
        add(
            "Status",
            [
                [
                    "deep": "Looked at closely", "full": "Fully read", "labels only": "Only rough labels so far",
                    "needs update": "Will be updated on the next read",
                ][text("status") ?? ""], text("error"),
            ])
        return out
    }
    func thumb(_ id: Int) async -> NSImage? {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/thumb/\(id)")!)
        r.setValue(
            "Bearer "
                + ((try? String(contentsOf: data.appendingPathComponent("api-token"), encoding: .utf8)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines),
            forHTTPHeaderField: "Authorization")
        return (try? await URLSession.shared.data(for: r)).flatMap { NSImage(data: $0.0) }
    }
    func addFolder() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true
        p.canChooseFiles = false
        p.prompt = "Add"
        if p.runModal() == .OK, let u = p.url { act("/sources", ["path": u.path]) }
    }
}

struct Home: View {
    @EnvironmentObject var m: Model
    @State var tab = 0
    var body: some View {
        VStack(spacing: 0) {
            Picker("", selection: $tab) {
                Text("Dashboard").tag(0)
                Text("Browse").tag(1)
                Text("Music Video").tag(2)
            }.pickerStyle(.segmented).labelsHidden().frame(width: 340).padding(.vertical, 12)
            Divider()
            if let p = m.problem {
                HStack {
                    Image(systemName: "exclamationmark.triangle")
                    Text(p).textSelection(.enabled)
                    Spacer()
                    Button("Dismiss") { m.problem = nil }
                }.padding(12).background(.orange.opacity(0.15))
            }
            if tab == 0 { Dashboard() } else if tab == 1 { Browse() } else { MusicVideo() }
        }
    }
}

struct Dashboard: View {
    @EnvironmentObject var m: Model
    func size(_ b: Int) -> String { ByteCountFormatter.string(fromByteCount: Int64(b), countStyle: .file) }
    func time(_ s: Int) -> String { s < 90 ? "about a minute" : s < 5400 ? "about \(s / 60) min" : "about \(Int((Double(s) / 3600).rounded())) hours" }
    var body: some View {
        if let s = m.status {
            let on = s.state == "running"
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    HStack(spacing: 12) {
                        Button {
                            m.update()
                        } label: {
                            Text("Read & Update Data").font(.headline).padding(.horizontal, 14).padding(.vertical, 6)
                        }.buttonStyle(.borderedProminent).disabled(on)
                        if on {
                            Button("Pause") { m.act("/pause") }
                            Button("Cancel") { m.act("/cancel") }
                        }
                        if s.state == "paused" {
                            Button("Resume") { m.act("/resume") }
                            Button("Cancel") { m.act("/cancel") }
                        }
                        if !on && s.failed + s.retrying > 0 { Button("Retry failed") { m.act("/retry") } }
                        Spacer()
                        if !on { Button("Try 25 first") { m.update(limit: 25) }.help("Reads 25 items so you can check the results") }
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        ProgressView(value: Double(s.cataloged), total: Double(max(1, s.in_scope)))
                        HStack {
                            Text([s.stage, s.message].filter { !$0.isEmpty }.joined(separator: " · ")).lineLimit(2)
                            Spacer()
                            if on, let e = s.eta_seconds { Text(time(e) + " left").monospacedDigit() }
                        }.font(.callout).foregroundStyle(.secondary)
                    }
                    Grid(alignment: .leading, horizontalSpacing: 40, verticalSpacing: 16) {
                        GridRow {
                            stat("Found", s.discovered.formatted())
                            stat("In your range", s.in_scope.formatted())
                            stat("Searchable by basics", s.basic.formatted())
                            stat("Fully read", s.cataloged.formatted())
                        }
                        GridRow {
                            stat("Looked at closely", s.deep.formatted())
                            stat("Waiting", s.waiting.formatted())
                            stat("Failed or incomplete", (s.failed + s.retrying).formatted())
                            stat("Speed", s.per_minute.map { "\($0.formatted()) per min" } ?? "–")
                        }
                    }
                    Text("Catalog \(size(s.db_bytes)) · Temporary files \(size(s.tmp_bytes)) · \(Int(s.free_gb)) GB free on this Mac").font(.caption)
                        .foregroundStyle(.secondary)
                    Divider()
                    HStack {
                        Text("Sources").font(.headline)
                        Spacer()
                        Button("Add folder or drive…") { m.addFolder() }
                    }
                    ForEach(s.sources) { x in
                        HStack {
                            Image(systemName: x.kind == "photos" ? "photo.on.rectangle" : "externaldrive")
                            Text(x.name)
                            Text(x.online == 1 ? "\(x.items.formatted()) items" : "Not connected · \(x.items.formatted()) items remembered").foregroundStyle(
                                .secondary)
                            Spacer()
                            if x.kind != "photos" {
                                Button("Remove") { m.act("/sources/remove", ["id": x.id]) }.disabled(on).help(
                                    "Forgets this folder. Your files stay where they are.")
                            }
                        }
                    }
                    Divider()
                    Options(s: s).id(s.settings.date_from + s.settings.date_to + s.settings.only_country).disabled(on)
                }.padding(24)
            }
        } else {
            Spacer()
            ProgressView("Starting")
            Spacer()
        }
    }
    func stat(_ n: String, _ v: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(v).font(.title2.monospacedDigit())
            Text(n).font(.caption).foregroundStyle(.secondary)
        }.frame(minWidth: 130, alignment: .leading)
    }
}

struct Options: View {
    @EnvironmentObject var m: Model
    let s: Status
    @State var from = Date()
    @State var to = Date()
    @State var country = ""
    static let f: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()
    func flag(_ t: String, _ k: String, _ v: Bool) -> some View { Toggle(t, isOn: Binding(get: { v }, set: { m.act("/settings", [k: $0]) })) }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Options").font(.headline)
            HStack {
                flag("Only read these dates", "limit_dates", s.settings.limit_dates)
                DatePicker("", selection: $from, displayedComponents: .date).labelsHidden()
                Text("to")
                DatePicker("", selection: $to, displayedComponents: .date).labelsHidden()
                Button("Set dates") { m.act("/settings", ["date_from": Self.f.string(from: from), "date_to": Self.f.string(from: to)]) }
            }
            HStack {
                Text("Only read this country")
                TextField("Everywhere", text: $country).frame(width: 160).onSubmit {
                    m.act("/settings", ["only_country": country.trimmingCharacters(in: .whitespaces)])
                }
                Button("Set") { m.act("/settings", ["only_country": country.trimmingCharacters(in: .whitespaces)]) }
                Text("Leave empty for everywhere").font(.caption).foregroundStyle(.secondary)
            }
            Toggle(
                "Videos only. Turn off to read photos too, after the videos.",
                isOn: Binding(get: { !s.settings.include_photos }, set: { m.act("/settings", ["include_photos": !$0]) }))
            flag("Use iCloud for items that are not on this Mac", "use_icloud", s.settings.use_icloud)
            HStack {
                Stepper(
                    "Temporary files up to \(s.settings.temp_limit_gb) GB",
                    onIncrement: { m.act("/settings", ["temp_limit_gb": min(50, s.settings.temp_limit_gb + 1)]) },
                    onDecrement: { m.act("/settings", ["temp_limit_gb": max(1, s.settings.temp_limit_gb - 1)]) }
                ).fixedSize()
                Spacer()
                Button("Back up catalog") { m.act("/backup") }
                Button("Export") { m.act("/export") }
            }
        }.onAppear {
            country = s.settings.only_country
            from = Self.f.date(from: s.settings.date_from) ?? from
            to = Self.f.date(from: s.settings.date_to) ?? to
        }
    }
}

struct Browse: View {
    @EnvironmentObject var m: Model
    @State var q = ""
    @State var place = ""
    @State var kind = ""
    @State var day = ""
    @State var speed = ""
    @State var picked = Set<Int>()
    @State var project = ""
    @State var asking = false
    @State var shown: Card?
    func go() { m.search(q, ["place": place, "kind": kind, "daytime": day, "speed": speed]) }
    func menu(_ t: String, _ b: Binding<String>, _ o: [(String, String)]) -> some View {
        Picker(t, selection: b) {
            Text("Any").tag("")
            ForEach(o, id: \.0) { Text($0.1).tag($0.0) }
        }.fixedSize().onChange(of: b.wrappedValue) { go() }
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                TextField("Try: peaceful sunset with warm colors", text: $q).textFieldStyle(.roundedBorder).onSubmit(go)
                Button("Search", action: go).keyboardShortcut(.defaultAction)
            }
            HStack(spacing: 16) {
                TextField("City or country", text: $place).textFieldStyle(.roundedBorder).frame(width: 150).onSubmit(go)
                menu("Type", $kind, [("video", "Videos"), ("photo", "Photos")])
                menu("Time", $day, [("day", "Day"), ("night", "Night"), ("sunrise_or_sunset", "Sunrise or sunset")])
                menu("Camera", $speed, [("slow", "Slow"), ("fast", "Fast")])
                Spacer()
                if m.searching { ProgressView().controlSize(.small) }
                Text(m.found).font(.callout).foregroundStyle(.secondary).lineLimit(1)
            }
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 230), spacing: 16)], alignment: .leading, spacing: 18) {
                    ForEach(m.cards) { c in
                        Tile(c: c, on: picked.contains(c.id), info: { shown = c }).onTapGesture { if picked.remove(c.id) == nil { picked.insert(c.id) } }
                    }
                }.padding(.vertical, 4)
            }
            HStack {
                Text(picked.isEmpty ? "Click clips to pick them." : "\(picked.count) picked").foregroundStyle(.secondary)
                Spacer()
                if !picked.isEmpty {
                    Button("Clear") { picked = [] }
                    Button("Get originals for Resolve…") { asking = true }.buttonStyle(.borderedProminent)
                }
            }
        }.padding(20).onAppear { if m.cards.isEmpty { go() } }
            .sheet(item: $shown) { Details(c: $0) }
            .alert("Name this project", isPresented: $asking) {
                TextField("Project name", text: $project)
                Button("Get originals") {
                    m.act("/retrieve", ["project": project, "clips": m.cards.filter { picked.contains($0.id) && $0.kind == "video" }.map { ["id": $0.id] }])
                    picked = []
                    m.found = "Copying to Movies > Fieldnotes AI Projects > \(project)"
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text(
                    (m.cards.contains { picked.contains($0.id) && $0.kind != "video" } ? "Photos are left out. Video projects use videos only. " : "")
                        + "The full-quality files go to Movies > Fieldnotes AI Projects. In Resolve choose File > Import > Timeline and pick Timeline.xml.")
            }
    }
}

struct Tile: View {
    @EnvironmentObject var m: Model
    let c: Card
    let on: Bool
    let info: () -> Void
    @State var img: NSImage?
    func clock(_ s: Double) -> String { String(format: "%d:%02d", Int(s) / 60, Int(s) % 60) }
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            ZStack {
                Color.gray.opacity(0.15)
                if let img { Image(nsImage: img).resizable().scaledToFit() }
            }.frame(height: 160).clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(on ? Color.accentColor : .clear, lineWidth: 3))
            Text([c.date, c.place, c.start.map { clock($0) + "–" + clock(c.end ?? 0) }].compactMap { $0 }.joined(separator: " · ")).font(.caption)
                .foregroundStyle(.secondary).lineLimit(1)
            Text(c.description).font(.callout).lineLimit(3)
            Button("Details", action: info).buttonStyle(.link).font(.caption)
            if let w = c.moods, !w.isEmpty { Text(w.joined(separator: ", ")).font(.caption).foregroundStyle(.secondary).lineLimit(1) }
        }.contentShape(Rectangle()).help(c.speech.map { c.description + "\n\nSaid: " + $0 } ?? c.description).task { img = await m.thumb(c.id) }
    }
}

struct Details: View {
    @EnvironmentObject var m: Model
    @Environment(\.dismiss) var close
    let c: Card
    @State var facts = [Fact]()
    @State var img: NSImage?
    @State var note = ""
    func load() async { do { facts = try await m.facts(c.id) } catch { note = error.localizedDescription } }
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let img {
                        Image(nsImage: img).resizable().scaledToFit().frame(maxWidth: .infinity, maxHeight: 240).clipShape(RoundedRectangle(cornerRadius: 6))
                    }
                    ForEach(facts) { f in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(f.title).font(.headline)
                            ForEach(Array(f.lines.enumerated()), id: \.offset) {
                                Text($0.element).font(.callout).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack {
                if c.kind == "video" {
                    Button("Look closer") {
                        m.act("/analyze", ["ids": [c.id]])
                        note = "Looking closer. This can take up to a minute."
                    }.disabled(m.status?.state == "running").help("Reads more frames of this clip and finds finer moments")
                }
                Text(note).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Close") { close() }.keyboardShortcut(.cancelAction)
            }
        }.padding(20).frame(width: 520, height: 640).task {
            img = await m.thumb(c.id)
            await load()
        }
        .onChange(of: m.status?.state) { _, now in
            if now == "idle" && !note.isEmpty {
                note = "Done."
                Task { await load() }
            }
        }
    }
}
