-- Turns a finished Fieldnotes timeline into a ready Resolve project: colour management, matched shots, a gentle look, coloured markers.
-- Works in the free Resolve. Start it from Workspace > Scripts. It does one job, written by finish.py: a new project, or (`into`) one more timeline in the open project, next to the older ones.
local HOME = os.getenv("HOME"); local ROOT = HOME .. "/Movies/Fieldnotes AI Projects/.resolve/"
local resolve = resolve or Resolve()
local job, shots, marks, notes, slow, fonts, skies = {}, {}, {}, {}, {}, {}, {}
local function split(l) local t = {} for x in (l .. "\t"):gmatch("(.-)\t") do t[#t + 1] = x end return t end
local function note(...) notes[#notes + 1] = table.concat({...}, "\t") end
local function finish(state, text)
  os.execute("mkdir -p " .. "'" .. ROOT .. "'"); local f = io.open(ROOT .. "result.txt", "w"); f:write("state\t", state, "\n"); if text then f:write("problem\t", text, "\n") end
  f:write(table.concat(notes, "\n"), "\n"); f:close(); print("Fieldnotes Finish: " .. state .. (text and (". " .. text) or ""))
end
local function sh(s) return "'" .. s:gsub("'", "'\\''") .. "'" end

local function main()
  local h = assert(io.open(ROOT .. "job.txt"), "There is no job. Run finish.py first.")
  for l in h:lines() do local t = split(l); if t[1] == "shot" then shots[#shots + 1] = t elseif t[1] == "marker" then marks[#marks + 1] = t elseif t[1] == "slow" then slow[#slow + 1] = tonumber(t[2]) elseif t[1] == "title" then job.title = t[2]; job.title_end = tonumber(t[3]); job.title_y = tonumber(t[4]) or .5 elseif t[1] == "sky" then skies[#skies + 1] = t elseif t[1] == "font" then fonts[#fonts + 1] = t else job[t[1]] = t[2] end end
  h:close(); os.rename(ROOT .. "job.txt", ROOT .. "job.done.txt")
  local pm = resolve:GetProjectManager(); local cur = pm:GetCurrentProject()
  if cur and not (cur:GetName() == "Untitled Project" and cur:GetTimelineCount() == 0) then pm:SaveProject() end      -- saving the empty start project would stop at a question
  local name, n = job.project, 1; local p
  if job.into then
    assert(cur and cur:GetName() == job.into, "Open the project " .. job.into .. " first"); p = cur
    for i = 1, p:GetTimelineCount() do assert(p:GetTimelineByIndex(i):GetName() ~= job.timeline, "There is already a timeline called " .. job.timeline) end      -- older ones are never touched
  else p = pm:CreateProject(name) end
  while not p and n < 30 do n = n + 1; name = job.project .. " " .. n; p = pm:CreateProject(name) end      -- never opens or changes an older one
  assert(p, "Resolve could not make a new project"); note("project", name)
  local set = {{"timelineResolutionWidth", job.width}, {"timelineResolutionHeight", job.height}, {"timelineFrameRate", job.fps}, {"colorScienceMode", "davinciYRGBColorManagedv2"}, {"isAutoColorManage", "0"}, {"rcmPresetMode", "Custom"}, {"separateColorSpaceAndGamma", "0"},
    {"colorSpaceInput", "Rec.709 Gamma 2.4"}, {"colorSpaceTimeline", "DaVinci WG/Intermediate"}, {"colorSpaceOutput", "Rec.709 Gamma 2.4"}, {"inputDRT", "DaVinci"}, {"outputDRT", "DaVinci"}}
  for _, s in ipairs(set) do if not job.into then p:SetSetting(s[1], s[2]) end; local got = tostring(p:GetSetting(s[1])); if got ~= s[2] and tonumber(got) ~= tonumber(s[2]) then note("warning", "Setting " .. s[1] .. " is " .. got .. ", wanted " .. s[2]) end end
  local mp = p:GetMediaPool(); local tl
  if job.into then      -- the clips that are already there are used again, only missing ones come in
    local have, new = {}, {}; local function walk(d) for _, c in ipairs(d:GetClipList()) do have[c:GetClipProperty("File Path") or ""] = true end; for _, s in ipairs(d:GetSubFolderList()) do walk(s) end end
    walk(mp:GetRootFolder()); for l in io.lines(ROOT .. "job.done.txt") do local t = split(l); if t[1] == "media" and not have[t[2]] then new[#new + 1] = t[2] end end
    if #new > 0 then mp:ImportMedia(new) end; note("new clips", #new)
    local all = {}; local function list(d) all[#all + 1] = d; for _, s in ipairs(d:GetSubFolderList()) do list(s) end end; list(mp:GetRootFolder())
    tl = mp:ImportTimelineFromFile(job.xml, {timelineName = job.timeline, importSourceClips = false, sourceClipsFolders = all})
  elseif job.xml then tl = mp:ImportTimelineFromFile(job.xml, {timelineName = job.timeline, importSourceClips = true}) end
  assert(tl, "Resolve could not import the timeline"); p:SetCurrentTimeline(tl)
  local items, start, fps = {}, tl:GetStartFrame(), tonumber(job.fps)
  for _, it in ipairs(tl:GetItemListInTrack("video", 1)) do if it:GetMediaPoolItem() or it:GetName() ~= "" then items[#items + 1] = it end end      -- a fade is listed like a shot, without a name
  assert(#items == #shots, "The timeline has " .. #items .. " shots, the plan has " .. #shots)
  tl:SetTrackName("video", 1, "Shots"); tl:SetTrackName("audio", 1, "Natural sound"); if tl:GetTrackCount("audio") > 1 then tl:SetTrackName("audio", 2, "Music") end
  if #marks > 0 then
    tl:DeleteMarkersByColor("All"); local ok = 0
    for _, m in ipairs(marks) do if tl:AddMarker(tonumber(m[2]), m[3], m[4], m[5], 1) then ok = ok + 1 end end; note("markers", ok, #marks)
  end
  local spaces = {}
  for i, it in ipairs(items) do local c = it:GetMediaPoolItem(); local s = c and c:GetClipProperty("Input Color Space") or "offline"; spaces[#spaces + 1] = s; note("shot", i, it:GetName(), s, it:GetStart() - start, it:GetEnd() - start) end
  -- iPhone HDR needs room above white, plain clips do not. Measured on a grey chart, see docs/RESOLVE.md.
  local hdr = 0; for _, x in ipairs(spaces) do if x:match("HLG") or x:match("ST2084") or x:match("PQ") then hdr = hdr + 1 end end
  local room = hdr > 0 and "HDR 1000" or "SDR 100"; if not job.into and not p:SetSetting("timelineWorkingLuminanceMode", room) then note("warning", "Working luminance could not be set to " .. room) end
  note("hdr shots", hdr); local f = io.open(ROOT .. "spaces.txt", "w"); f:write(table.concat(spaces, "\n"), "\n"); f:close()
  for _, i in ipairs(slow) do if not items[i]:SetProperty("RetimeProcess", 3) then note("warning", "Smooth slow motion was refused on shot " .. i) end end      -- 3 is optical flow

  for i, it in ipairs(items) do local z, r = it:GetProperty("ZoomX"), it:GetProperty("RotationAngle"); if math.abs(z - 1) > .001 or math.abs(r) > .001 then note("framing", i, z, r, it:GetProperty("Pan"), it:GetProperty("Tilt")) end end
  -- The title is its own small timeline on track V2, so its words and letters stay editable: right-click it > Open in Timeline.
  local function title()
    if not job.title then return end
    if #fonts == 0 then fonts = {{"font", "0", "DIN Condensed", "Bold", ".3"}} end; if tl:GetTrackCount("video") < 2 then tl:AddTrack("video") end; tl:SetTrackName("video", 2, "Title")
    for i, f in ipairs(fonts) do      -- one small timeline for each style of letters, each up to the next one
      local own = mp:CreateEmptyTimeline((job.into and job.timeline .. " title " or "Title ") .. job.title .. (#fonts > 1 and (" " .. i .. " " .. f[3]) or "")); assert(own, "no title timeline"); p:SetCurrentTimeline(own)
      local it = own:InsertFusionTitleIntoTimeline("Text+"); assert(it, "Resolve has no Text+ title"); local comp = it:GetFusionCompByIndex(1); local t = comp:FindToolByID("TextPlus"); assert(t, "Text+ could not be opened")
      for _, v in ipairs({{"StyledText", job.title}, {"Font", f[3]}, {"Style", f[4]}, {"Size", tonumber(f[5])}, {"CharacterSpacing", 1.08}, {"Center", {.5, job.title_y}}, {"Enabled3", 1}, {"SoftnessX3", 4}, {"SoftnessY3", 4}, {"Opacity3", .6}, {"Offset3", {.02, -.02}}}) do t:SetInput(v[1], v[2]) end
      if t:GetInput("Font") ~= f[3] then note("warning", "The letters " .. f[3] .. " are not on this Mac") end
      local clip; for _, folder in ipairs({mp:GetRootFolder(), mp:GetCurrentFolder()}) do for _, c in ipairs(folder:GetClipList()) do if c:GetName() == own:GetName() then clip = c end end end
      p:SetCurrentTimeline(tl); assert(clip, "the title is not in the media pool"); local a, b = tonumber(f[2]), fonts[i + 1] and tonumber(fonts[i + 1][2]) or job.title_end
      mp:AppendToTimeline({{mediaPoolItem = clip, startFrame = 0, endFrame = b - a, mediaType = 1, trackIndex = 2, recordFrame = start + a}})
    end
    local got = tl:GetItemListInTrack("video", 2) or {}; assert(#got == #fonts, "the title did not land on its track")
    for i, it in ipairs(got) do
      if hdr > 0 and not it:SetCDL({NodeIndex = "1", Slope = "1.55 1.55 1.55", Offset = "0 0 0", Power = "1 1 1", Saturation = "1"}) then note("warning", "The title stays light grey") end      -- plain white is only light grey beside HDR clips. Slope, not offset: an offset turns the shadow grey
      note("title", job.title, fonts[i][3], it:GetStart() - start, it:GetEnd() - start)
    end
  end
  local function film()
    if not job.video then return end
    local dir, name = job.video:match("(.*)/(.-)%.mp4$"); resolve:OpenPage("deliver"); assert(p:SetCurrentRenderFormatAndCodec("mp4", "H264"), "MP4 is not available")
    p:SetRenderSettings({SelectAllFrames = true, TargetDir = dir, CustomName = name, ExportVideo = true, ExportAudio = true, FormatWidth = tonumber(job.width), FormatHeight = tonumber(job.height), VideoQuality = 20000})
    local id = p:AddRenderJob(); assert(id and id ~= "" and p:StartRendering({id}), "the video could not be started"); local n = 0
    while p:IsRenderingInProgress() and n < 900 do os.execute("sleep 1"); n = n + 1 end; local s = p:GetRenderJobStatus(id) or {}; note("video", tostring(s.JobStatus), tostring(s.CompletionPercentage)); p:DeleteRenderJob(id)
  end
  local function last_steps()
    local a, b = pcall(title); if not a then p:SetCurrentTimeline(tl); note("warning", "Title: " .. tostring(b)) end
    pm:SaveProject(); a, b = pcall(film); if not a then note("warning", "Video: " .. tostring(b)) end; resolve:OpenPage("edit"); pm:SaveProject()
  end
  if job.look == "none" then last_steps(); return end

  resolve:OpenPage("color"); local base = math.floor(fps + .5)
  local function code(f) f = math.floor(f); return string.format("%02d:%02d:%02d:%02d", math.floor(f / base / 3600), math.floor(f / base / 60) % 60, math.floor(f / base) % 60, f % base) end
  local function bytes(f) local h = io.open(f, "rb"); if not h then return "" end local d = h:read("*a"); h:close(); return d end
  local last = ""
  local function pictures(round)
    os.execute("mkdir -p " .. sh(ROOT .. "frames")); local ok = 0
    for i, it in ipairs(items) do
      for k, part in ipairs({.15, .5, .85}) do
        tl:SetCurrentTimecode(code(it:GetStart() + part * (it:GetEnd() - it:GetStart())))
        local f, try = string.format("%sframes/%d_%02d_%d.jpg", ROOT, round, i, k), 0      -- Resolve sometimes hands over the frame before
        repeat
          try = try + 1; local done = p:ExportCurrentFrameAsStill(f); local d = bytes(f)
          if done and d ~= "" and d ~= last then last = d; ok = ok + 1; break end
          os.execute("sleep 0.2")
        until try > 5
      end
    end; note("pictures", round, ok)
  end
  local function measure(round)
    local c = "/opt/homebrew/bin/python3.12 -B " .. sh(job.tool) .. " measure " .. round .. " 2>&1"; local h = io.popen(c); local out = h:read("*a"); h:close(); local n = 0
    for l in out:gmatch("[^\n]+") do
      local t = split(l)
      if t[1] == "cdl" then
        local ok = items[tonumber(t[2])]:SetCDL({NodeIndex = t[3], Slope = t[4], Offset = t[5], Power = t[6], Saturation = t[7]}); if ok then n = n + 1 else note("warning", "Colour was refused on shot " .. t[2] .. " node " .. t[3]) end
      elseif t[1] == "note" then note(l) end
    end
    if (n == 0 or not out:match("\nend")) and round < 3 then error("Measuring failed: " .. out:sub(1, 300)) end
  end
  for i, it in ipairs(items) do
    it:AddVersion("Fieldnotes " .. job.look, 0)                                                     -- "Version 1" stays as it was filmed
    if not it:GetNodeGraph():ApplyGradeFromDRX(job.nodes, 0) then error("The empty nodes could not be loaded") end
  end
  measure(0); pictures(1); measure(1); pictures(2); measure(2)
  if #skies > 0 then p:RefreshLUTList() end; for _, s in ipairs(skies) do if not items[tonumber(s[2])]:SetLUT(2, s[3]) then note("warning", "The blue sky was refused on shot " .. s[2]) end end
  pictures(3); measure(3)
  os.execute("rm -rf " .. sh(ROOT .. "frames")); tl:SetCurrentTimecode(code(start)); last_steps()
end
local ok, err = pcall(main)
finish(ok and "done" or "failed", not ok and tostring(err) or nil)
