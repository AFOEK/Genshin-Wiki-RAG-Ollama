import { useEffect, useState } from 'react';
import {
  Alert,
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Box,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  Divider,
  FormControl,
  FormControlLabel,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import SendIcon from '@mui/icons-material/Send';
import { askQuestion, getHealth } from './api';
import type { AskResponse, HealthResponse } from './api';

const RETRIEVERS = [
  '',
  'hybrid',
  'hybrid_all',
  'faiss',
  'bm25',
  'hybrid_hyde',
  'hybrid_splade',
  'hybrid_turbovec',
  'hybrid_graph',
];

export default function App() {
  const [question, setQuestion] = useState('');
  const [retriever, setRetriever] = useState('');
  const [directTopK, setDirectTopK] = useState(12);
  const [broadTopK, setBroadTopK] = useState(60);
  const [showContext, setShowContext] = useState(false);

  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<AskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const handleSubmit = async () => {
    if (!question.trim() || loading) return;
    setLoading(true);
    setError(null);
    setResponse(null);
    try {
      const res = await askQuestion({
        question,
        retriever: retriever || null,
        direct_top_k: directTopK,
        broad_top_k: broadTopK,
        show_context: showContext,
      });
      setResponse(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box className="min-h-screen py-8 px-4">
      <Box className="max-w-3xl mx-auto">
        <Stack direction="row" spacing={2} sx={{ alignItems: 'center', mb: 3 }}>
          <Typography variant="h5" fontWeight={700}>
            Genshin Impact RAG QnA
          </Typography>
          <Box className="flex-1" />
          {health && (
            <>
              <Chip
                label={`profile: ${health.profile ?? '—'}`}
                size="small"
                variant="outlined"
              />
              <Chip
                label={`retriever: ${health.default_retriever}`}
                size="small"
                variant="outlined"
              />
            </>
          )}
        </Stack>

        <Paper elevation={2} className="p-6 mb-4">
          <Stack spacing={2}>
            <TextField
              label="Question"
              multiline
              minRows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. What are Zhongli's ascension materials?"
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                  handleSubmit();
                }
              }}
              fullWidth
            />

            <Stack direction="row" spacing={2} useFlexGap sx={{ flexWrap: 'wrap' }}>
              <FormControl size="small" className="min-w-[180px]">
                <InputLabel>Retriever</InputLabel>
                <Select
                  label="Retriever"
                  value={retriever}
                  onChange={(e) => setRetriever(e.target.value)}
                >
                  {RETRIEVERS.map((r) => (
                    <MenuItem key={r} value={r}>
                      {r || '(config default)'}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>

              <TextField
                label="direct_top_k"
                type="number"
                size="small"
                value={directTopK}
                onChange={(e) => setDirectTopK(Number(e.target.value) || 1)}
                className="w-32"
                slotProps={{ htmlInput: { min: 1, max: 200 } }}
              />

              <TextField
                label="broad_top_k"
                type="number"
                size="small"
                value={broadTopK}
                onChange={(e) => setBroadTopK(Number(e.target.value) || 1)}
                className="w-32"
                slotProps={{ htmlInput: { min: 1, max: 500 } }}
              />
            </Stack>

            <Stack direction="row" alignItems="center" spacing={2}>
              <FormControlLabel
                control={
                  <Checkbox
                    checked={showContext}
                    onChange={(e) => setShowContext(e.target.checked)}
                  />
                }
                label="Show context chunks"
              />
              <Box className="flex-1" />
              <Button
                variant="contained"
                onClick={handleSubmit}
                disabled={loading || !question.trim()}
                startIcon={
                  loading ? (
                    <CircularProgress size={16} color="inherit" />
                  ) : (
                    <SendIcon />
                  )
                }
              >
                {loading ? 'Thinking…' : 'Ask'}
              </Button>
            </Stack>
          </Stack>
        </Paper>

        {error && (
          <Alert severity="error" className="mb-4">
            {error}
          </Alert>
        )}

        {response && (
          <Paper elevation={2} className="p-6">
            <Box className="whitespace-pre-wrap mb-3">
              {response.answer}
            </Box>

            <Stack direction="row" spacing={1} alignItems="center">
              <Chip label={response.retriever} size="small" />
              <Typography variant="caption" color="text.secondary">
                {(response.elapsed_ms / 1000).toFixed(2)} s
              </Typography>
            </Stack>

            {response.chunks && response.chunks.length > 0 && (
              <Box className="mt-4">
                <Divider className="mb-2" />
                <Typography variant="subtitle2" gutterBottom>
                  Retrieved chunks ({response.chunks.length})
                </Typography>
                {response.chunks.map((c) => (
                  <Accordion key={c.chunk_id} disableGutters>
                    <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                      <Typography variant="body2" className="truncate">
                        <strong>#{c.chunk_id}</strong> · {c.title}
                        <span className="text-gray-500 ml-2">
                          ({c.source})
                        </span>
                      </Typography>
                    </AccordionSummary>
                    <AccordionDetails>
                      <Typography
                        variant="body2"
                        className="whitespace-pre-wrap"
                      >
                        {c.text}
                      </Typography>
                    </AccordionDetails>
                  </Accordion>
                ))}
              </Box>
            )}
          </Paper>
        )}
      </Box>
    </Box>
  );
}