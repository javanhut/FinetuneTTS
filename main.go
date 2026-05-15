// main.go — Go gateway. Owns the public API; delegates inference to the worker.
package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"time"
)

const workerURL = "http://127.0.0.1:8000/tts"

type ttsReq struct {
	Text    string `json:"text"`
	Speaker int    `json:"speaker"`
}

var workerClient = &http.Client{Timeout: 120 * time.Second}

func handleTTS(w http.ResponseWriter, r *http.Request) {
	var req ttsReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	body, _ := json.Marshal(req)
	resp, err := workerClient.Post(workerURL, "application/json", bytes.NewReader(body))
	if err != nil {
		http.Error(w, "worker unreachable", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	w.Header().Set("Content-Type", "audio/wav")
	io.Copy(w, resp.Body)
}

func main() {
	http.HandleFunc("/v1/tts", handleTTS)
	log.Println("gateway on :8080")
	log.Fatal(http.ListenAndServe(":8080", nil))
}
