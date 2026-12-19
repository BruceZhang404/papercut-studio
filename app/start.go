package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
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
			io.WriteString(w, strings.Replace(string(page), "LOCAL_TOKEN", token, 1))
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
		if q.Device == "gpu" && runtime.GOOS == "windows" {
			backend = "vulkan"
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
