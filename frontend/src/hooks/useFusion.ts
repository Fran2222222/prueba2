// src/hooks/useFusion.ts
import { useEffect, useState } from "react";
import { fetchFusion, FusionResponse } from "../api";

export function useFusion(opts: {
  station?: string;
  date_from?: string;
  date_to?: string;
  topk?: number;
}) {
  const [data, setData] = useState<FusionResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    let mounted = true;
    setLoading(true);
    setError(null);
    fetchFusion(opts)
      .then((d) => mounted && setData(d))
      .catch((e) => mounted && setError(e))
      .finally(() => mounted && setLoading(false));
    return () => {
      mounted = false;
    };
  }, [opts.station, opts.date_from, opts.date_to, opts.topk]);

  return { data, loading, error };
}
