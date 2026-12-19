package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	"image/draw"
	"image/png"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

type Request struct {
	Prompt, Device    string
	Size, Steps, Seed int
}

// PapercutRequest is the JSON body of POST /papercut (AI image-to-papercut).
type PapercutRequest struct {
	Image          string  `json:"image"` // data URL (data:image/...;base64,...) or raw base64
	Prompt         string  `json:"prompt"`
	Description    string  `json:"description"` // optional extra description (alias of prompt)
	Mode           string  `json:"mode"`        // smart | yang | yin | yinyang
	Decoration     float64 `json:"decoration"`  // 0.2 .. 1.0
	Strength       float64 `json:"strength"`    // 0.70 .. 0.96
	Steps          int     `json:"steps"`
	Size           int     `json:"size"`
	Seed           int64   `json:"seed"` // -1 = random
	RemoveBg       bool    `json:"removeBg"`
	ForceConnected bool    `json:"forceConnected"`
	BridgeStrength float64 `json:"bridgeStrength"`
	MinWidthMM     float64 `json:"minWidthMM"`
	MinHoleMM      float64 `json:"minHoleMM"`
	SizeCM         float64 `json:"sizeCM"`
	PaperColor     string  `json:"paperColor"`
	BgColor        string  `json:"bgColor"`
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"ok": false, "error": msg})
}

func isHexColor(s string) bool {
	if len(s) != 7 || s[0] != '#' {
		return false
	}
	_, err := strconv.ParseUint(s[1:], 16, 32)
	return err == nil
}

func clampF(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// handlePapercut validates a /papercut request, writes the uploaded image to a
// private temp dir, runs the Python pipeline (which reuses the local
// Z-Image-Turbo sd-cli for img2img) and streams back its result JSON. The result
// embeds stage dataURLs, final PNG/mask/SVG and full metrics.
func handlePapercut(w http.ResponseWriter, r *http.Request, lock chan bool, token, url string) {
	if r.Method != "POST" || r.Header.Get("X-Local") != token || r.Header.Get("Origin") != url {
		http.Error(w, "forbidden", 403)
		return
	}
	select {
	case lock <- true:
		defer func() { <-lock }()
	default:
		writeJSONError(w, http.StatusConflict, "已有生成任务运行中，请等待当前任务完成（约 10–20 秒）后重试")
		return
	}
	var q PapercutRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 28<<20)).Decode(&q); err != nil {
		writeJSONError(w, http.StatusBadRequest, "请求格式错误或图片过大（原图上限 15 MB）")
		return
	}
	// ---- normalise optional parameters
	if q.Prompt == "" {
		q.Prompt = q.Description
	}
	q.Prompt = strings.TrimSpace(q.Prompt)
	if len([]rune(q.Prompt)) > 200 {
		writeJSONError(w, http.StatusBadRequest, "补充描述请控制在 200 字以内")
		return
	}
	if q.Mode == "" {
		q.Mode = "smart"
	}
	switch q.Mode {
	case "smart", "yang", "yin", "yinyang":
	default:
		writeJSONError(w, http.StatusBadRequest, "未知的刻法选项")
		return
	}
	if q.Strength == 0 {
		q.Strength = 0.90
	}
	if q.Strength < 0.50 || q.Strength > 0.98 {
		writeJSONError(w, http.StatusBadRequest, "艺术化程度需在 0.70–0.96 之间")
		return
	}
	if q.Decoration == 0 {
		q.Decoration = 0.62
	}
	q.Decoration = clampF(q.Decoration, 0, 1)
	if q.Steps == 0 {
		q.Steps = 8
	}
	if q.Steps < 1 || q.Steps > 16 {
		writeJSONError(w, http.StatusBadRequest, "采样步数需在 1–16 之间")
		return
	}
	if q.Size == 0 {
		q.Size = 768
	}
	if q.Size != 512 && q.Size != 640 && q.Size != 768 && q.Size != 1024 {
		writeJSONError(w, http.StatusBadRequest, "生成尺寸仅支持 512 / 640 / 768 / 1024")
		return
	}
	if q.Seed < -1 || q.Seed > 2147483647 {
		writeJSONError(w, http.StatusBadRequest, "随机种子需为 0–2147483647，留空表示随机")
		return
	}
	if q.BridgeStrength == 0 {
		q.BridgeStrength = 1.0
	}
	q.BridgeStrength = clampF(q.BridgeStrength, 0.3, 2.5)
	if q.MinWidthMM < 0 {
		q.MinWidthMM = 0.6
	}
	if q.MinWidthMM > 8 {
		writeJSONError(w, http.StatusBadRequest, "最小线宽请控制在 0–8 mm")
		return
	}
	if q.MinHoleMM < 0 {
		q.MinHoleMM = 1.5
	}
	if q.MinHoleMM > 20 {
		writeJSONError(w, http.StatusBadRequest, "最小镂空请控制在 0–20 mm")
		return
	}
	if q.SizeCM == 0 {
		q.SizeCM = 21
	}
	if q.SizeCM < 5 || q.SizeCM > 120 {
		writeJSONError(w, http.StatusBadRequest, "成品边长请控制在 5–120 cm")
		return
	}
	if q.PaperColor == "" {
		q.PaperColor = "#c9271c"
	}
	if !isHexColor(q.PaperColor) {
		writeJSONError(w, http.StatusBadRequest, "纸色格式应为 #rrggbb")
		return
	}
	if q.BgColor == "" {
		q.BgColor = "#fffdf7"
	}
	if q.BgColor != "transparent" && !isHexColor(q.BgColor) {
		writeJSONError(w, http.StatusBadRequest, "背景色格式应为 #rrggbb 或 transparent")
		return
	}
	// ---- decode uploaded image (data URL or raw base64)
	img := strings.TrimSpace(q.Image)
	if img == "" {
		writeJSONError(w, http.StatusBadRequest, "请先选择要转换的照片")
		return
	}
	ext := ".img"
	mime := ""
	if strings.HasPrefix(img, "data:") {
		comma := strings.Index(img, ",")
		if comma < 0 {
			writeJSONError(w, http.StatusBadRequest, "图片数据格式错误")
			return
		}
		meta := img[5:comma]
		if !strings.Contains(meta, ";base64") {
			writeJSONError(w, http.StatusBadRequest, "图片需以 base64 dataURL 上传")
			return
		}
		mime = strings.SplitN(meta, ";", 2)[0]
		switch mime {
		case "image/jpeg", "image/jpg":
			ext = ".jpg"
		case "image/png":
			ext = ".png"
		case "image/webp":
			ext = ".webp"
		default:
			writeJSONError(w, http.StatusBadRequest, "仅支持 JPEG / PNG / WebP 图片")
			return
		}
		img = img[comma+1:]
	}
	img = strings.Map(func(r rune) rune {
		if r == '\n' || r == '\r' || r == ' ' || r == '\t' {
			return -1
		}
		return r
	}, img)
	data, err := base64.StdEncoding.DecodeString(img)
	if err != nil {
		if d2, e2 := base64.RawStdEncoding.DecodeString(img); e2 == nil {
			data = d2
		} else {
			writeJSONError(w, http.StatusBadRequest, "图片 base64 解码失败")
			return
		}
	}
	if len(data) < 64 {
		writeJSONError(w, http.StatusBadRequest, "图片内容为空或已损坏")
		return
	}
	if len(data) > 15<<20 {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "图片过大（上限 15 MB），请压缩后重试")
		return
	}
	// ---- run the Python pipeline
	runDir, _ := os.Getwd()
	script := filepath.Join(runDir, "papercut_ai.py")
	if st, err := os.Stat(script); err != nil || st.IsDir() {
		writeJSONError(w, http.StatusInternalServerError, "缺少 AI 图生剪纸脚本 papercut_ai.py，请使用完整发行包")
		return
	}
	jobDir, err := os.MkdirTemp("", "papercut-job-")
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "无法创建临时目录："+err.Error())
		return
	}
	defer os.RemoveAll(jobDir)
	inputPath := filepath.Join(jobDir, "input"+ext)
	outDir := filepath.Join(jobDir, "out")
	jsonOut := filepath.Join(jobDir, "result.json")
	if err := os.WriteFile(inputPath, data, 0600); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "无法写入临时文件："+err.Error())
		return
	}
	py := os.Getenv("PAPERCUT_PYTHON")
	if py == "" {
		py = "python3"
	}
	seed := q.Seed
	if seed < 0 {
		seed = -1
	}
	args := []string{
		script, "--input", inputPath, "--out-dir", outDir, "--json-out", jsonOut, "--data-urls",
		"--prompt", q.Prompt, "--mode", q.Mode,
		"--decoration", strconv.FormatFloat(q.Decoration, 'f', 3, 64),
		"--strength", strconv.FormatFloat(q.Strength, 'f', 3, 64),
		"--steps", strconv.Itoa(q.Steps), "--size", strconv.Itoa(q.Size), "--seed", strconv.FormatInt(seed, 10),
		"--bridge-strength", strconv.FormatFloat(q.BridgeStrength, 'f', 3, 64),
		"--min-width-mm", strconv.FormatFloat(q.MinWidthMM, 'f', 2, 64),
		"--min-hole-mm", strconv.FormatFloat(q.MinHoleMM, 'f', 2, 64),
		"--size-cm", strconv.FormatFloat(q.SizeCM, 'f', 2, 64),
		"--paper-color", q.PaperColor, "--bg-color", q.BgColor,
		"--timeout", "180",
	}
	if q.RemoveBg {
		args = append(args, "--remove-bg")
	} else {
		args = append(args, "--no-bg")
	}
	if q.ForceConnected {
		args = append(args, "--force-connected")
	} else {
		args = append(args, "--no-force-connected")
	}
	started := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), 240*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, py, args...)
	cmd.Dir = runDir
	cmd.Env = append(os.Environ(), "PYTHONUNBUFFERED=1", "PYTHONIOENCODING=utf-8")
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	runErr := cmd.Run()
	elapsed := time.Since(started).Seconds()
	// Always prefer the pipeline's structured error JSON (friendly Chinese text).
	if raw, e := os.ReadFile(jsonOut); e == nil {
		var probe struct {
			OK    bool   `json:"ok"`
			Error string `json:"error"`
		}
		if json.Unmarshal(raw, &probe) == nil {
			if probe.OK {
				if json.Valid(raw) {
					fmt.Printf("[papercut] ok in %.1fs (%d chars result, mode=%s strength=%.2f)\n", elapsed, len(raw), q.Mode, q.Strength)
					w.Header().Set("Content-Type", "application/json; charset=utf-8")
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write(raw)
					return
				}
			} else if runErr != nil {
				msg := probe.Error
				if msg == "" {
					msg = "AI 图生剪纸处理失败"
				}
				fmt.Printf("[papercut] error after %.1fs: %s\n", elapsed, msg)
				writeJSONError(w, http.StatusUnprocessableEntity, msg)
				return
			}
		}
	}
	// No structured result: report timeout / crash with a log tail.
	detail := strings.TrimSpace(buf.String())
	if len(detail) > 800 {
		detail = detail[len(detail)-800:]
	}
	detail = strings.ReplaceAll(detail, "\x00", "")
	if ctx.Err() == context.DeadlineExceeded {
		writeJSONError(w, http.StatusGatewayTimeout, "AI 图生剪纸超时（超过 240 秒），请降低生成尺寸或重试")
		return
	}
	if r.Context().Err() != nil {
		return
	}
	fmt.Printf("[papercut] pipeline crashed after %.1fs: %v | %s\n", elapsed, runErr, detail)
	msg := "AI 图生剪纸处理失败，请查看启动窗口日志后重试"
	if detail != "" {
		msg += "：" + detail[max(0, len(detail)-240):]
	}
	writeJSONError(w, http.StatusInternalServerError, msg)
}

// ===== 写实图生剪纸 · FLUX.2 klein 4B =====

type RealPaperRequest struct {
	Image    string  `json:"image"`    // prepared reference image data URL (JPEG/PNG/WebP)
	Prompt   string  `json:"prompt"`   // full instruction prompt (frontend composes with priority/style)
	Strength float64 `json:"strength"` // denoise / redraw strength 0.30 .. 1.00 (default 1.00)
	Steps    int     `json:"steps"`    // 4 / 8 / 12 presets, default 12
	Size     int     `json:"size"`     // 512 / 640 / 768 / 1024
	Seed     int64   `json:"seed"`     // -1 = random
	Low      bool    `json:"low"`      // low-VRAM / CPU assisted mode
}

type realModelSpec struct {
	name string
	size int64
}

var realKleinModels = []realModelSpec{
	{"models/flux-2-klein-4b-Q4_0.gguf", 2460378560},
	{"models/Qwen3-4B-Q4_K_M.gguf", 2497281312},
	{"models/flux2-vae.safetensors", 336211292},
}

func realKleinReady(runDir string) bool {
	for _, m := range realKleinModels {
		st, err := os.Stat(filepath.Join(runDir, m.name))
		if err != nil || st.IsDir() || st.Size() != m.size {
			return false
		}
	}
	if _, err := os.Stat(filepath.Join(runDir, "cuda", "sd-cli")); err != nil {
		return false
	}
	return true
}

func decodeRealImage(img string) ([]byte, string, error) {
	img = strings.TrimSpace(img)
	if img == "" {
		return nil, "", fmt.Errorf("请先上传一张参考照片")
	}
	ext := ".img"
	if strings.HasPrefix(img, "data:") {
		comma := strings.Index(img, ",")
		if comma < 0 {
			return nil, "", fmt.Errorf("图片数据格式错误")
		}
		meta := img[5:comma]
		if !strings.Contains(meta, ";base64") {
			return nil, "", fmt.Errorf("图片需以 base64 dataURL 上传")
		}
		mime := strings.SplitN(meta, ";", 2)[0]
		switch mime {
		case "image/jpeg", "image/jpg":
			ext = ".jpg"
		case "image/png":
			ext = ".png"
		case "image/webp":
			ext = ".webp"
		default:
			return nil, "", fmt.Errorf("仅支持 JPEG / PNG / WebP 图片")
		}
		img = img[comma+1:]
	}
	img = strings.Map(func(r rune) rune {
		if r == '\n' || r == '\r' || r == ' ' || r == '\t' {
			return -1
		}
		return r
	}, img)
	data, err := base64.StdEncoding.DecodeString(img)
	if err != nil {
		if d2, e2 := base64.RawStdEncoding.DecodeString(img); e2 == nil {
			data = d2
		} else {
			return nil, "", fmt.Errorf("图片 base64 解码失败")
		}
	}
	if len(data) < 64 {
		return nil, "", fmt.Errorf("图片内容为空或已损坏")
	}
	if len(data) > 15<<20 {
		return nil, "", fmt.Errorf("图片过大（上限 15 MB），请压缩后重试")
	}
	return data, ext, nil
}

// alignPaperRedPNG calibrates the generated red-paper pixels to the editor's
// default paper red (#c9271c = 201,39,28) while preserving the photorealistic
// luminance/shading and leaving white/neutral background pixels untouched.
// The model often returns pinkish/crimson highlights (B >= G, hue ~340-355deg)
// or dark crimson blocks; this shifts paper hues to the warm orange-red default
// and gently boosts saturation/value for consistency with 纸上生花's red paper.
func alignPaperRedPNG(data []byte, target [3]uint8) ([]byte, error) {
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	src := image.NewNRGBA(img.Bounds())
	draw.Draw(src, src.Bounds(), img, img.Bounds().Min, draw.Src)
	// target HSV (hue as sector position 0..1 within the red 0-60deg sector)
	tr := float64(target[0]) / 255.0
	tg := float64(target[1]) / 255.0
	tb := float64(target[2]) / 255.0
	tV := tr
	tS := (tr - tb) / tr
	// hSector = 1 - (1 - G/V)/S  => matches #c9271c exactly
	tH := 1.0 - (1.0-tg/tV)/tS
	// monotone smoothstep helpers inline via closure
	var wsum float64
	pix := src.Pix
	for y := 0; y < src.Rect.Dy(); y++ {
		row := y * src.Stride
		for x := 0; x < src.Rect.Dx(); x++ {
			i := row + x*4
			r, g, b := float64(pix[i])/255.0, float64(pix[i+1])/255.0, float64(pix[i+2])/255.0
			mx := math.Max(r, math.Max(g, b))
			mn := math.Min(r, math.Min(g, b))
			redness := (r - math.Max(g, b)) * 255.0
			if redness <= 8.0 || mx <= 1e-5 {
				continue
			}
			t := (redness - 8.0) / (42.0 - 8.0)
			if t < 0 {
				t = 0
			} else if t > 1 {
				t = 1
			}
			w := t * t * (3 - 2*t)
			S := (mx - mn) / mx
			Sp := 0.38 + 0.62*S
			if Sp > 0.90 {
				Sp = 0.90
			}
			Vp := (mx + 0.45*(tV-mx)) * 0.97
			if Vp < 0 {
				Vp = 0
			} else if Vp > 1 {
				Vp = 1
			}
			rp := Vp
			gp := Vp * (1.0 - Sp*(1.0-tH))
			bp := Vp * (1.0 - Sp)
			nr := r*(1-w) + rp*w
			ng := g*(1-w) + gp*w
			nb := b*(1-w) + bp*w
			pix[i] = uint8(math.Max(0, math.Min(255, math.Round(nr*255))))
			pix[i+1] = uint8(math.Max(0, math.Min(255, math.Round(ng*255))))
			pix[i+2] = uint8(math.Max(0, math.Min(255, math.Round(nb*255))))
			wsum += w
		}
	}
	_ = wsum
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func handleRealPaper(w http.ResponseWriter, r *http.Request, lock chan bool, token, url string) {
	if r.Method != "POST" || r.Header.Get("X-Local") != token || r.Header.Get("Origin") != url {
		http.Error(w, "forbidden", 403)
		return
	}
	select {
	case lock <- true:
		defer func() { <-lock }()
	default:
		writeJSONError(w, http.StatusConflict, "已有生成任务运行中，请等待当前任务完成（约十余秒）后重试")
		return
	}
	var q RealPaperRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 28<<20)).Decode(&q); err != nil {
		writeJSONError(w, http.StatusBadRequest, "请求格式错误或图片过大（原图上限 15 MB）")
		return
	}
	imgData, ext, err := decodeRealImage(q.Image)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	q.Prompt = strings.TrimSpace(q.Prompt)
	if q.Prompt == "" {
		writeJSONError(w, http.StatusBadRequest, "请先写下想保留或强调的内容")
		return
	}
	if len([]rune(q.Prompt)) > 4000 {
		writeJSONError(w, http.StatusBadRequest, "描述过长，请精简后重试")
		return
	}
	if q.Strength == 0 {
		q.Strength = 1.00
	}
	if q.Strength < 0.25 || q.Strength > 1.0 {
		writeJSONError(w, http.StatusBadRequest, "重绘强度需在 30%–100% 之间")
		return
	}
	if q.Steps == 0 {
		q.Steps = 12
	}
	if q.Steps < 1 || q.Steps > 16 {
		writeJSONError(w, http.StatusBadRequest, "采样步数需在 1–16 步之间（推荐 4 / 8 / 12 步）")
		return
	}
	if q.Size == 0 {
		q.Size = 512
	}
	if q.Size < 256 || q.Size > 1024 || q.Size%64 != 0 {
		writeJSONError(w, http.StatusBadRequest, "生成尺寸需为 256–1024 且为 64 的倍数")
		return
	}
	if q.Seed < -1 || q.Seed > 2147483647 {
		writeJSONError(w, http.StatusBadRequest, "随机种子需为 0–2147483647，留空表示随机")
		return
	}
	seed := q.Seed
	if seed < 0 {
		seed = time.Now().UnixNano() % 2147483647
		if seed < 0 {
			seed = -seed
		}
	}
	runDir, _ := os.Getwd()
	if !realKleinReady(runDir) {
		writeJSONError(w, http.StatusServiceUnavailable, "FLUX.2 klein 4B 模型文件缺失或不完整，请检查 run/models 下的三个权重文件与 run/cuda/sd-cli")
		return
	}
	jobDir, err := os.MkdirTemp("", "realcut-")
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "无法创建临时目录："+err.Error())
		return
	}
	defer os.RemoveAll(jobDir)
	refPath := filepath.Join(jobDir, "reference"+ext)
	outPath := filepath.Join(jobDir, "realistic.png")
	if err := os.WriteFile(refPath, imgData, 0600); err != nil {
		writeJSONError(w, http.StatusInternalServerError, "无法写入临时参考图："+err.Error())
		return
	}
	sdcli := filepath.Join(runDir, "cuda", "sd-cli")
	args := []string{
		"--diffusion-model", realKleinModels[0].name,
		"--llm", realKleinModels[1].name,
		"--vae", realKleinModels[2].name,
		"-r", refPath, // FLUX.2 reference latents: preserves subject + composition
		"-i", refPath, // init image: --strength gives a real "redraw strength" knob (0.30..0.90)
		"--strength", strconv.FormatFloat(q.Strength, 'f', 2, 64),
		"--cfg-scale", "1.0",
		"--sampling-method", "euler",
		"--steps", strconv.Itoa(q.Steps),
		"-W", strconv.Itoa(q.Size), "-H", strconv.Itoa(q.Size),
		"-s", strconv.FormatInt(seed, 10),
		"-p", q.Prompt,
		"-o", outPath,
	}
	if q.Low {
		args = append(args, "--offload-to-cpu", "--vae-tiling")
	} else {
		args = append(args, "--vae-tiling")
	}
	started := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), 10*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, sdcli, args...)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+filepath.Dir(sdcli), "PYTHONUNBUFFERED=1")
	var buf bytes.Buffer
	log, logErr := os.Create(filepath.Join(runDir, "real-latest.log"))
	if logErr == nil {
		defer log.Close()
		cmd.Stdout = io.MultiWriter(log, &buf)
		cmd.Stderr = cmd.Stdout
	} else {
		cmd.Stdout = &buf
		cmd.Stderr = &buf
	}
	runErr := cmd.Run()
	elapsed := time.Since(started).Seconds()
	if runErr != nil || ctx.Err() != nil {
		tail := strings.TrimSpace(buf.String())
		if len(tail) > 900 {
			tail = tail[len(tail)-900:]
		}
		tail = strings.ReplaceAll(tail, "\x00", "")
		fmt.Printf("[realpaper] failed after %.1fs: %v | %s\n", elapsed, runErr, tail)
		if ctx.Err() == context.DeadlineExceeded {
			writeJSONError(w, http.StatusGatewayTimeout, "写实重绘超时（超过 10 分钟），请降低尺寸或开启低显存模式后重试")
			return
		}
		msg := "写实重绘失败，请查看启动窗口或 real-latest.log 后重试"
		if tail != "" {
			msg += "：" + tail[max(0, len(tail)-260):]
		}
		writeJSONError(w, http.StatusUnprocessableEntity, msg)
		return
	}
	outData, err := os.ReadFile(outPath)
	if err != nil || len(outData) < 128 {
		writeJSONError(w, http.StatusInternalServerError, "模型未返回有效的 PNG 图片")
		return
	}
	// Calibrate the generated red paper to the editor's default paper red (#c9271c).
	targetRed := [3]uint8{201, 39, 28}
	if aligned, aerr := alignPaperRedPNG(outData, targetRed); aerr == nil {
		outData = aligned
	} else {
		fmt.Printf("[realpaper] color alignment skipped: %v\n", aerr)
	}
	if logErr == nil {
		// best-effort short summary in the persistent log
		if lf, e := os.OpenFile(filepath.Join(runDir, "real-latest.log"), os.O_APPEND|os.O_WRONLY, 0644); e == nil {
			fmt.Fprintf(lf, "\n[done] realpaper %.2fs seed=%d size=%d strength=%.2f steps=%d low=%v\n", elapsed, seed, q.Size, q.Strength, q.Steps, q.Low)
			lf.Close()
		}
	}
	fmt.Printf("[realpaper] ok in %.1fs seed=%d size=%d strength=%.2f steps=%d low=%v\n", elapsed, seed, q.Size, q.Strength, q.Steps, q.Low)
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"ok": true, "image": "data:image/png;base64," + base64.StdEncoding.EncodeToString(outData),
		"seed": seed, "size": q.Size, "steps": q.Steps, "strength": q.Strength,
		"elapsed": mathRound(elapsed, 1), "engine": "flux-2-klein-4b", "low": q.Low, "colorAligned": "#c9271c",
	})
}

func mathRound(v float64, digits int) float64 {
	p := 1.0
	for i := 0; i < digits; i++ {
		p *= 10
	}
	return float64(int64(v*p+0.5)) / p
}

func main() {
	root, _ := os.Executable()
	os.Chdir(filepath.Dir(root))
	l, e := net.Listen("tcp4", "127.0.0.1:0")
	if e != nil {
		panic(e)
	}
	key := make([]byte, 24)
	rand.Read(key)
	token := hex.EncodeToString(key)
	url := "http://" + l.Addr().String()
	lock := make(chan bool, 1)
	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.Host != l.Addr().String() {
			http.Error(w, "invalid host", 403)
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("X-Frame-Options", "DENY")
		if r.URL.Path == "/" {
			page, err := os.ReadFile("studio.html")
			if err != nil {
				http.Error(w, "Extract the complete ZIP first.", 500)
				return
			}
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			io.WriteString(w, strings.ReplaceAll(string(page), "LOCAL_TOKEN", token))
			return
		}
		if r.URL.Path == "/papercut" {
			handlePapercut(w, r, lock, token, url)
			return
		}
		if r.URL.Path == "/realpaper" {
			handleRealPaper(w, r, lock, token, url)
			return
		}
		if r.URL.Path == "/installed" {
			wd, _ := os.Getwd()
			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			_ = json.NewEncoder(w).Encode(map[string]any{"klein": realKleinReady(wd)})
			return
		}
		if r.Method != "POST" || r.URL.Path != "/generate" || r.Header.Get("X-Local") != token || r.Header.Get("Origin") != url {
			http.Error(w, "forbidden", 403)
			return
		}
		select {
		case lock <- true:
			defer func() { <-lock }()
		default:
			http.Error(w, "已有任务运行中", 409)
			return
		}
		var q Request
		if json.NewDecoder(http.MaxBytesReader(w, r.Body, 16384)).Decode(&q) != nil || q.Size < 256 || q.Size > 1024 || q.Size%64 != 0 || q.Steps < 1 || q.Steps > 12 || len(q.Prompt) < 1 || len(q.Prompt) > 5000 {
			http.Error(w, "请检查描述和尺寸", 400)
			return
		}
		backend := "cpu"
		if q.Device == "gpu" {
			if runtime.GOOS == "windows" {
				backend = "vulkan"
			} else {
				backend = "cuda"
			}
		}
		exe := "sd-cli"
		if runtime.GOOS == "windows" {
			exe += ".exe"
		}
		dir, _ := filepath.Abs(backend)
		files := []string{"models/z_image_turbo-Q4_0.gguf", "models/Qwen3-4B-Instruct-2507-Q4_K_S.gguf", "models/ae.safetensors"}
		for i, n := range []int64{3683370944, 2383309920, 335304388} {
			if f, err := os.Stat(files[i]); err != nil || f.Size() != n {
				http.Error(w, "模型文件缺失或不完整，请检查解压目录 "+files[i], 500)
				return
			}
		}
		dest, err := os.MkdirTemp("", "chun")
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		defer os.RemoveAll(dest)
		out := filepath.Join(dest, "art.png")
		args := []string{"--diffusion-model", files[0], "--llm", files[1], "--vae", files[2], "--cfg-scale", "1", "--steps", strconv.Itoa(q.Steps), "-W", strconv.Itoa(q.Size), "-H", strconv.Itoa(q.Size), "-s", strconv.Itoa(q.Seed), "--mmap", "--sampling-method", "euler", "-t", strconv.Itoa(min(12, runtime.NumCPU())), "-p", q.Prompt, "-o", out}
		if backend == "vulkan" {
			args = append(args, "--offload-to-cpu", "--vae-tiling")
		}
		// A CUDA-enabled sd-cli still auto-selects the GPU; force CPU mode
		// explicitly so the "CPU" option works on machines without a usable GPU.
		if backend == "cpu" {
			args = append(args, "--backend", "cpu")
		}
		ctx, cancel := context.WithTimeout(r.Context(), 2*time.Hour)
		defer cancel()
		cmd := exec.CommandContext(ctx, filepath.Join(dir, exe), args...)
		cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+dir)
		log, e := os.Create("latest.log")
		if e != nil {
			http.Error(w, "请将程序解压至可写文件夹", 500)
			return
		}
		defer log.Close()
		cmd.Stdout = io.MultiWriter(log, os.Stdout)
		cmd.Stderr = cmd.Stdout
		if err := cmd.Run(); err != nil {
			http.Error(w, "生成失败，请查看 latest.log，或切换 CPU 并降低尺寸。"+err.Error(), 500)
			return
		}
		w.Header().Set("Content-Type", "image/png")
		http.ServeFile(w, r, out)
	})
	fmt.Println("JianChun AI  |  Keep this window open. Ctrl+C to exit.\n", url)
	if runtime.GOOS == "windows" {
		exec.Command("rundll32.exe", "url.dll,FileProtocolHandler", url).Start()
	} else {
		exec.Command("xdg-open", url).Start()
	}
	http.Serve(l, nil)
}
