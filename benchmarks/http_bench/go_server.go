// Go's net/http, same routes as the others. GOMAXPROCS decides how many
// cores it uses.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

func send(w http.ResponseWriter, status int, body []byte, contentType string) {
	w.Header().Set("content-type", contentType)
	w.Header().Set("content-length", fmt.Sprint(len(body)))
	w.WriteHeader(status)
	w.Write(body)
}

func sendJSON(w http.ResponseWriter, value any) {
	body, _ := json.Marshal(value)
	send(w, 200, body, "application/json")
}

func main() {
	port := flag.Int("port", 18085, "port")
	flag.Parse()
	_, file, _, _ := runtime.Caller(0)
	index, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../examples/http_router_sim/index.html"))
	if err != nil {
		index, _ = os.ReadFile("examples/http_router_sim/index.html")
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		send(w, 200, index, "text/html")
	})
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		send(w, 200, []byte(`{"status":"ok"}`), "application/json")
	})
	mux.HandleFunc("GET /users/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		sendJSON(w, map[string]string{"id": id, "name": "User " + id})
	})
	mux.HandleFunc("GET /users/{id}/posts/{post_id}", func(w http.ResponseWriter, r *http.Request) {
		sendJSON(w, map[string]string{"user_id": r.PathValue("id"), "post_id": r.PathValue("post_id")})
	})
	mux.HandleFunc("POST /echo", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed any
		json.Unmarshal(body, &parsed)
		sendJSON(w, map[string]any{"echo": parsed})
	})
	mux.HandleFunc("GET /assets/{rest...}", func(w http.ResponseWriter, r *http.Request) {
		send(w, 200, []byte("serving asset: "+strings.TrimPrefix(r.URL.Path, "/assets/")+"\n"), "text/plain")
	})
	http.ListenAndServe(fmt.Sprintf("127.0.0.1:%d", *port), mux)
}
