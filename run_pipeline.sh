#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-run}"

# -----------------------------
# Detect runtime profile
# -----------------------------
if [[ -z ${RAG_PROFILE:-} ]]; then
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        RAG_PROFILE=hpc
    elif [[ -r /proc/device-tree/model ]] &&
         grep -aq 'Raspberry Pi 5' /proc/device-tree/model; then
        RAG_PROFILE=rpi5
    else
        RAG_PROFILE=default
    fi
fi

case "$RAG_PROFILE" in
    default|rpi5|hpc)
        export RAG_PROFILE
        ;;
    *)
        echo "[ERROR] Unknown RAG_PROFILE: $RAG_PROFILE" >&2
        exit 1
        ;;
esac

# Keep the scheduled command and its PID lock, storage, backups and uploads intact.
# "local" runs the Python pipeline only. "embed" reuses existing SQLite chunks.
if [[ "$MODE" == run && "${CRON_MODE:-0}" != 1 && ( -n "${SLURM_JOB_ID:-}" || "${RAG_PROFILE:-}" == hpc ) ]]; then
    MODE=local
fi

case "$MODE" in
    run|local|embed|nuke|clean_all)
        LOCK="/tmp/genshin_rag_pipeline.lock"
        if [ -f "$LOCK" ]; then
            LOCKED_PID=$(cat "$LOCK" 2>/dev/null || true)
            if [ -n "${LOCKED_PID:-}" ] && kill -0 "$LOCKED_PID" 2>/dev/null; then
                if [ "${CRON_MODE:-0}" = "1" ]; then
                    echo "[LOCK] Already running (PID $LOCKED_PID); skipping"
                    exit 0
                fi
                echo "[LOCK] Already running (PID $LOCKED_PID)" >&2
                exit 1
            fi
            echo "[LOCK] Removing stale lock $LOCK" >&2
            rm -f "$LOCK"
        fi
        echo "$$" > "$LOCK"
        trap 'rm -f "$LOCK"' EXIT
        ;;
esac

if [[ "$MODE" == local || "$MODE" == embed ]]; then
    if [[ -f "$SCRIPT_DIR/.venv/bin/activate" ]]; then
        source "$SCRIPT_DIR/.venv/bin/activate"
    fi

    if [[ "$MODE" == embed ]]; then
        python3 rag/main.py --PROFILE="$RAG_PROFILE" --EMBED_ONLY=True

    elif [[ "$RAG_PROFILE" == hpc ]]; then
        python3 rag/main.py --PROFILE=hpc --DB_CRAWL=False --DB_REPAIR=False --DB_AUDIT=False --FAISS_AUDIT=True

    else
        python3 rag/main.py --PROFILE="$RAG_PROFILE" --FAISS_MIGRATE=True --FAISS_OVERWRITE=True --FAISS_AUDIT=True
    fi

    exit 0
fi

NUKE_CONFIRM="${NUKE_CONFIRM:-0}"

PRIMARY_ROOT="${PRIMARY_ROOT:-/mnt/ssd/genshin_rag}"
PRIMARY_MOUNT="${PRIMARY_MOUNT:-/mnt/ssd}"
SECONDARY_ROOT="${SECONDARY_ROOT:-$HOME/Documents/Genshin-Wiki-RAG-Ollama/rag}"

resolve_storage_root() {
    if command -v mountpoint >/dev/null 2>&1; then
        if mountpoint -q "$PRIMARY_MOUNT" && [ -d "$PRIMARY_ROOT" ] && [ -w "$PRIMARY_ROOT" ]; then
            echo "[STORAGE] Using PRIMARY: $PRIMARY_ROOT" >&2
            printf '%s\n' "$PRIMARY_ROOT"
            return 0
        fi
    elif [ -d "$PRIMARY_ROOT" ] && [ -w "$PRIMARY_ROOT" ]; then
        echo "[STORAGE] Using PRIMARY: $PRIMARY_ROOT" >&2
        printf '%s\n' "$PRIMARY_ROOT"
        return 0
    fi

    echo "[STORAGE] Primary unavailable, falling back to: $SECONDARY_ROOT" >&2
    mkdir -p "$SECONDARY_ROOT"

    if [ -d "$SECONDARY_ROOT" ] && [ -w "$SECONDARY_ROOT" ]; then
        printf '%s\n' "$SECONDARY_ROOT"
        return 0
    fi

    echo "[STORAGE] ERROR: Neither storage root is usable" >&2
    exit 1
}

STORAGE_ROOT="$(resolve_storage_root)"
DATA_ROOT="$STORAGE_ROOT/data"
EXPORT_ROOT="$STORAGE_ROOT/exports"

LOG_ROOT="rag/logs"
KAGGLE_CHUNKS_ROOT="rag/chunks_kaggle"
LOCAL_RAG_DATA_ROOT="rag/data"

mkdir -p "$DATA_ROOT" "$EXPORT_ROOT"

safe_rm_rf() {
    local target="$1"

    if [ -z "$target" ] || [ "$target" = "/" ]; then
        echo "[SAFETY] Refusing to delete unsafe path: '$target'"
        exit 1
    fi

    if [ -e "$target" ]; then
        echo "[CLEAN] Removing: $target"
        rm -rf "$target"
    else
        echo "[CLEAN] Not found, skipping: $target"
    fi
}

clean_logs() {
    safe_rm_rf "$LOG_ROOT"
    mkdir -p "$LOG_ROOT"
}

clean_exports() {
    safe_rm_rf "$EXPORT_ROOT"
    mkdir -p "$EXPORT_ROOT"
}

nuke_all() {
    if [ "$NUKE_CONFIRM" != "1" ]; then
        echo "[SAFETY] This will delete DB, FAISS, FTS data, TurboVec, local rag/data, Kaggle chunks, and logs."
        echo "[SAFETY] Run with:"
        echo "         NUKE_CONFIRM=1 ./run_pipeline.sh nuke"
        exit 1
    fi

    echo "[NUKE] Full rebuild requested."

    safe_rm_rf "$DATA_ROOT"
    safe_rm_rf "$LOG_ROOT"
    safe_rm_rf "$KAGGLE_CHUNKS_ROOT"
    safe_rm_rf "$LOCAL_RAG_DATA_ROOT"

    mkdir -p "$DATA_ROOT"
    mkdir -p "$LOG_ROOT"
}

export PATH="$PATH:$HOME/.local/bin"

sudo renice -n -10 -p $$ 2>/dev/null || true

LOG="rag/logs/pipeline_run.log"
mkdir -p rag/logs

case "$MODE" in
    run)
        ;;
    nuke|clean_all)
        nuke_all
        ;;
    clean_logs)
        clean_logs
        exit 0
        ;;
    clean_exports)
        clean_exports
        exit 0
        ;;
    *)
        echo "Usage:"
        echo "  ./run_pipeline.sh"
        echo "  NUKE_CONFIRM=1 ./run_pipeline.sh nuke"
        echo "  NUKE_CONFIRM=1 ./run_pipeline.sh clean_all"
        echo "  ./run_pipeline.sh clean_logs"
        echo "  ./run_pipeline.sh clean_exports"
        exit 1
        ;;
esac

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"
}

compress_db_snapshot() {
    local DB="$DATA_ROOT/genshin_rag.db"
    local EXPORT_DIR="$EXPORT_ROOT"
    local TS
    TS="$(date '+%Y%m%d_%H%M%S')"

    local SNAPSHOT="$EXPORT_DIR/genshin_rag_${TS}.compact.db"
    local ARCHIVE_7Z="$EXPORT_DIR/genshin_rag_${TS}.db.7z"
    local ARCHIVE_TAR_ZST="$EXPORT_DIR/genshin_rag_${TS}.db.tar.zst"
    local ARCHIVE_TAR_GZ="$EXPORT_DIR/genshin_rag_${TS}.db.tar.gz"

    mkdir -p "$EXPORT_DIR"

    if [ ! -f "$DB" ]; then
        log "[EXPORT] DB not found: $DB"
        return 1
    fi

    log "[EXPORT] Creating SQLite checkpoint"
    sqlite3 "$DB" "PRAGMA wal_checkpoint(TRUNCATE);"

    log "[EXPORT] Creating compact DB snapshot: $SNAPSHOT"
    rm -f "$SNAPSHOT"
    sqlite3 "$DB" "VACUUM INTO '$SNAPSHOT';"

    log "[EXPORT] Running integrity check on snapshot"
    local CHECK
    CHECK="$(sqlite3 "$SNAPSHOT" "PRAGMA integrity_check;")"

    if [ "$CHECK" != "ok" ]; then
        log "[EXPORT] Integrity check failed: $CHECK"
        rm -f "$SNAPSHOT"
        return 1
    fi

    log "[EXPORT] Snapshot integrity OK"

    if command -v 7z >/dev/null 2>&1; then
        log "[EXPORT] Compressing with 7z: $ARCHIVE_7Z"
        nice -n 10 ionice -c2 -n7 7z a -t7z -mx=9 -mmt=on "$ARCHIVE_7Z" "$SNAPSHOT"
        log "[EXPORT] Done: $ARCHIVE_7Z"

    elif command -v zstd >/dev/null 2>&1; then
        log "[EXPORT] Compressing with tar.zst: $ARCHIVE_TAR_ZST"
        (
            cd "$EXPORT_DIR"
            nice -n 10 ionice -c2 -n7 tar --zstd -cf "$(basename "$ARCHIVE_TAR_ZST")" "$(basename "$SNAPSHOT")"
        )
        log "[EXPORT] Done: $ARCHIVE_TAR_ZST"

    else
        log "[EXPORT] Compressing with tar.gz: $ARCHIVE_TAR_GZ"
        (
            cd "$EXPORT_DIR"
            nice -n 10 ionice -c2 -n7 tar -czf "$(basename "$ARCHIVE_TAR_GZ")" "$(basename "$SNAPSHOT")"
        )
        log "[EXPORT] Done: $ARCHIVE_TAR_GZ"
    fi

    log "[EXPORT] Archive size:"
    ls -lh "$EXPORT_DIR"/genshin_rag_"$TS".db.* | tee -a "$LOG"

    rm -f "$SNAPSHOT"
    log "[EXPORT] Removed temporary snapshot: $SNAPSHOT"
}

compress_neo4j_snapshot() {
    local DB_NAME="${NEO4J_DATABASE:-neo4j}"
    local EXPORT_DIR="$EXPORT_ROOT/neo4j"
    local TS
    TS="$(date '+%Y%m%d_%H%M%S')"

    local DUMP_DIR="$EXPORT_DIR/.dump_${TS}"
    local DUMP_FILE="$DUMP_DIR/${DB_NAME}.dump"

    local ARCHIVE_7Z="$EXPORT_DIR/genshin_neo4j_${TS}.dump.7z"
    local ARCHIVE_ZST="$EXPORT_DIR/genshin_neo4j_${TS}.dump.zst"
    local ARCHIVE_GZ="$EXPORT_DIR/genshin_neo4j_${TS}.dump.gz"

    local neo4j_admin="${NEO4J_ADMIN_BIN:-}"
    local neo4j_bin="${NEO4J_BIN:-}"
    local was_running=0

    [ -n "$neo4j_admin" ] || neo4j_admin="$(command -v neo4j-admin || true)"
    [ -n "$neo4j_bin" ] || neo4j_bin="$(command -v neo4j || true)"

    if [ -z "$neo4j_admin" ]; then
        log "[NEO4J-EXPORT] neo4j-admin not found"
        return 1
    fi

    mkdir -p "$EXPORT_DIR"
    rm -rf "$DUMP_DIR"
    mkdir -p "$DUMP_DIR"

    if [ -n "$neo4j_bin" ] && "$neo4j_bin" status >/dev/null 2>&1; then
        was_running=1
        log "[NEO4J-EXPORT] Stopping Neo4j for offline dump"

        if ! "$neo4j_bin" stop; then
            log "[NEO4J-EXPORT] Failed to stop Neo4j"
            rm -rf "$DUMP_DIR"
            return 1
        fi
    fi

    log "[NEO4J-EXPORT] Dumping database=$DB_NAME"

    if ! "$neo4j_admin" database dump "$DB_NAME" \
        --to-path="$DUMP_DIR" \
        --overwrite-destination=true; then

        log "[NEO4J-EXPORT] Database dump failed"

        if [ "$was_running" -eq 1 ]; then
            "$neo4j_bin" start || true
        fi

        rm -rf "$DUMP_DIR"
        return 1
    fi

    if [ "$was_running" -eq 1 ]; then
        log "[NEO4J-EXPORT] Restarting Neo4j"

        if ! "$neo4j_bin" start; then
            log "[NEO4J-EXPORT] WARNING: Neo4j failed to restart"
        fi
    fi

    if [ ! -f "$DUMP_FILE" ]; then
        log "[NEO4J-EXPORT] Expected dump not found: $DUMP_FILE"
        return 1
    fi

    if command -v 7z >/dev/null 2>&1; then
        log "[NEO4J-EXPORT] Compressing with 7z: $ARCHIVE_7Z"

        if ! nice -n 10 ionice -c2 -n7 \
            7z a -t7z -mx=9 -mmt=on "$ARCHIVE_7Z" "$DUMP_FILE"; then
            log "[NEO4J-EXPORT] 7z compression failed"
            return 1
        fi

        log "[NEO4J-EXPORT] Done: $ARCHIVE_7Z"
        ls -lh "$ARCHIVE_7Z" | tee -a "$LOG"

    elif command -v zstd >/dev/null 2>&1; then
        log "[NEO4J-EXPORT] Compressing with zstd: $ARCHIVE_ZST"

        if ! nice -n 10 ionice -c2 -n7 \
            zstd -19 -T0 -f "$DUMP_FILE" -o "$ARCHIVE_ZST"; then
            log "[NEO4J-EXPORT] zstd compression failed"
            return 1
        fi

        log "[NEO4J-EXPORT] Done: $ARCHIVE_ZST"
        ls -lh "$ARCHIVE_ZST" | tee -a "$LOG"

    else
        log "[NEO4J-EXPORT] Compressing with gzip: $ARCHIVE_GZ"

        if ! nice -n 10 ionice -c2 -n7 \
            gzip -9 -c "$DUMP_FILE" > "$ARCHIVE_GZ"; then
            log "[NEO4J-EXPORT] gzip compression failed"
            return 1
        fi

        log "[NEO4J-EXPORT] Done: $ARCHIVE_GZ"
        ls -lh "$ARCHIVE_GZ" | tee -a "$LOG"
    fi

    rm -rf "$DUMP_DIR"
    log "[NEO4J-EXPORT] Removed temporary Neo4j dump"
}

log "Pipeline starting (cron=${CRON_MODE:-0})"

#rm -rf /mnt/ssd/genshin_rag/data/* &&  rm -rf rag/logs/* && rm -rf rag/chunks_kaggle && rm -rf rag/data/*

if [ -f "$SCRIPT_DIR/.venv/bin/activate" ]; then
    log "[ENV] Activating project venv"
    source "$SCRIPT_DIR/.venv/bin/activate"
elif [ -n "${CONDA_PREFIX:-}" ]; then
    log "[ENV] Using active Conda environment: $CONDA_DEFAULT_ENV"
else
    log "[ENV] ERROR: Neither project venv nor active Conda environment found"
    exit 1
fi
log "[ENV] Python: $(python3 -c 'import sys; print(sys.executable)')"

log "Starting crawl, repair, audit, and FAISS migrations"
if ! python3 rag/main.py --DB_CRAWL=True --DB_AUDIT=True --DB_REPAIR=True --FAISS_MIGRATE=True --FAISS_AUDIT=True --FAISS_OVERWRITE=True --TURBOVEC_MIGRATE=True --TURBOVEC_OVERWRITE=True --TURBOVEC_AUDIT=True --FTS_SYNC=True --PARENT_SYNC=True --GRAPH_SYNC=False --GRAPH_FORCE=False --GRAPH_PRUNE=False; then
    log "[CRAWL] FATAL — main pipeline stage failed, aborting before export/Kaggle upload"
    exit 1
fi
log "Crawling, repair, audit, FAISS, FTS5, and parent-child records builds. Done"

#log "Creating Neo4j records"
#python3 rag/main.py --DB_CRAWL=False --GRAPH_SYNC=True --GRAPH_FORCE=True --GRAPH_PRUNE=True
#log "Neo4j graph records finished"

log "Compressing compact SQLite DB snapshot"
compress_db_snapshot || log "[EXPORT] DB compression failed — continuing"
log "DB compression step finished"

log "Compressing Neo4j graph snapshot"
compress_neo4j_snapshot || log "[EXPORT] Neo4j compression failed — continuing"
log "Neo4j compression step finished"

#log "Creating SPLADE records"
#python3 rag/main.py --DB_CRAWL=False --DB_AUDIT=False --SPLADE_MIGRATE=True --SPLADE_OVERWRITE=False --BACKEND=ollama || log "[SPLADE] Error check run_pipeline.log for more info"
#log "SPLADE records finished"

log "Extracting chunks"
python3 kaggle_tools/extract_chunks.py
log "Done extracting chunks"

log "Uploading to Kaggle"
python3 kaggle_tools/upload.py --dataset-slug "AFOEK88/genshin-rag-chunks" --dataset-title "Genshin RAG Chunks Data" || log "Failed upload to Kaggle, try again"
log "Done upload"

log "Test first local embedding"
python3 rag/test.py --question "What is Zhongli signature weapon?" --retriever hybrid --direct_top_k 20 --backend ollama || log "Test failed — continuing"
log "First testing done"

# log "Kaggle kernel pull, swap FAISS and pull embeddings"
# python3 kaggle_tools/pull.py --wait --replace-faiss --poll-interval 300 --kernel-timeout 18000 || log "Failed pull from Kaggle, train again"
# log "Done pull finish"

# log "Test second local embedding with better embeddings"
# python3 rag/test.py --question "What is Zhongli signature weapon?" --retriever hybrid --direct_top_k 20
# log "Second testing done"