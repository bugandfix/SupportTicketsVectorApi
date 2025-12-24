using CsvHelper;
using CsvHelper.Configuration;
using Microsoft.Extensions.VectorData;
using Microsoft.SemanticKernel.Connectors.SqlServer;
using System.Globalization;
using System.Reflection;



var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

#region Configuration

var cfg = builder.Configuration;
var env = builder.Environment;

var sqlConnectionString = cfg["VectorStore:SqlConnectionString"]!;
var collectionName = cfg["VectorStore:CollectionName"]!;
var embeddingDimensionFromConfig = int.Parse(cfg["VectorStore:EmbeddingDimension"]!);
var defaultTopK = int.Parse(cfg["VectorStore:TopK"]!);

var ollamaBaseUrl = cfg["Ollama:BaseUrl"]!;
var ollamaEmbeddingModel = cfg["Ollama:EmbeddingModel"]!;

// Put CSV next to appsettings.json and set this in appsettings:
// "Ingest": { "CsvFileName": "customer_support_tickets.csv" }
var csvFileName = cfg["Ingest:CsvFileName"]!;
var defaultCsvPath = Path.Combine(env.ContentRootPath, csvFileName);

#endregion

#region Validate embedding dimension (must match attribute literal)

if (embeddingDimensionFromConfig != 768)
{
    throw new InvalidOperationException(
        $"Embedding dimension mismatch.\n" +
        $"appsettings.json VectorStore:EmbeddingDimension = {embeddingDimensionFromConfig}\n" +
        $"Program.cs attribute uses 768.\n" +
        $"Fix: make them equal.");
}

#endregion

#region Infrastructure

var httpClient = new HttpClient { BaseAddress = new Uri(ollamaBaseUrl) };
var embedder = new OllamaEmbeddingClient(httpClient, ollamaEmbeddingModel);

try
{
    var initialCollection = new SqlServerCollection<int, SupportTicketRecord>(sqlConnectionString, collectionName);
    await VectorStoreHelpers.EnsureCollectionExistsAsync(initialCollection);
    Console.WriteLine($"✓ Collection '{collectionName}' is ready.");
}
catch (Exception ex)
{
    Console.WriteLine($"✗ Failed to create collection: {ex.Message}");
    Console.WriteLine($"Inner: {ex.InnerException?.Message}");
    throw;
}

#endregion

#region POST /ingest


app.MapPost("/ingest", async (IngestRequest? req) =>
{
    var csvPath = !string.IsNullOrWhiteSpace(req?.CsvPath)
        ? req!.CsvPath!
        : defaultCsvPath;

    if (!File.Exists(csvPath))
        return Results.BadRequest($"CSV not found: {csvPath}");

    var csvConfig = new CsvConfiguration(CultureInfo.InvariantCulture)
    {
        HasHeaderRecord = true,
        MissingFieldFound = null,
        BadDataFound = null,
        DetectDelimiter = true,
        PrepareHeaderForMatch = args =>
            new string(args.Header
                .Trim()
                .ToLowerInvariant()
                .Where(c => c != ' ' && c != '_' && c != '-' && c != '\t')
                .ToArray())
    };

    List<SupportTicketCsvRow> rows;
    using (var reader = new StreamReader(csvPath))
    using (var csv = new CsvReader(reader, csvConfig))
    {
        csv.Context.RegisterClassMap<SupportTicketCsvRowMap>();
        rows = csv.GetRecords<SupportTicketCsvRow>().ToList();
    }

    if (rows.Count == 0)
        return Results.BadRequest("CSV contained no rows.");

    if (req?.MaxRows is > 0)
        rows = rows.Take(req.MaxRows.Value).ToList();

    int upserted = 0;

    // Create fresh collection instance for this request
    var collection = new SqlServerCollection<int, SupportTicketRecord>(sqlConnectionString, collectionName);

    foreach (var row in rows)
    {
        var text =
            $"Subject: {row.TicketSubject}\n" +
            $"Description: {row.TicketDescription}\n" +
            $"Product: {row.ProductPurchased}\n" +
            $"Priority: {row.TicketPriority}\n" +
            $"Status: {row.TicketStatus}\n" +
            $"Channel: {row.TicketChannel}\n" +
            $"Resolution: {row.Resolution}";

        var vector = await embedder.EmbedAsync(text);

        if (vector.Length != 768)
            return Results.Problem($"Ollama returned {vector.Length} dimensions, expected 768.");

        var record = new SupportTicketRecord
        {
            TicketId = row.TicketId,
            TicketSubject = row.TicketSubject ?? "",
            TicketDescription = row.TicketDescription ?? "",
            ProductPurchased = row.ProductPurchased ?? "",
            TicketPriority = row.TicketPriority ?? "",
            TicketStatus = row.TicketStatus ?? "",
            TicketChannel = row.TicketChannel ?? "",
            CustomerSatisfactionRating = row.CustomerSatisfactionRating,
            Embedding = vector
        };

        // Use direct UpsertAsync like your original working code
        await collection.UpsertAsync(record);
        upserted++;
    }

    return Results.Ok(new { message = "Ingest completed", csvPath, upserted });
});

#endregion

#region GET /search?q=...

app.MapGet("/search", async (string q, int? top) =>
{
    if (string.IsNullOrWhiteSpace(q))
        return Results.BadRequest("Query parameter 'q' is required.");

    var topK = top is > 0 ? top.Value : defaultTopK;
    var queryVector = await embedder.EmbedAsync(q);
    if (queryVector.Length != 768)
        return Results.Problem($"Ollama returned {queryVector.Length} dimensions, expected 768.");

    try
    {
        using var collection = new SqlServerCollection<int, SupportTicketRecord>(sqlConnectionString, collectionName);

        Console.WriteLine("Starting search...");
        var results = VectorStoreHelpers.SearchTopK(collection, queryVector, topK);

        // Try to materialize everything immediately
        var materializedResults = new List<dynamic>();
        await foreach (dynamic r in results)
        {
            materializedResults.Add(r);
        }

        Console.WriteLine($"Materialized {materializedResults.Count} results");

        var response = new List<object>();
        foreach (dynamic r in materializedResults)
        {
            var resultType = r.GetType();
            var recordProp = resultType.GetProperty("Record");
            var scoreProp = resultType.GetProperty("Score");

            SupportTicketRecord rec = recordProp.GetValue(r);
            double? score = scoreProp?.GetValue(r);

            response.Add(new
            {
                rec.TicketId,
                rec.TicketSubject,
                rec.TicketPriority,
                rec.TicketStatus,
                rec.ProductPurchased,
                rec.TicketChannel,
                rec.CustomerSatisfactionRating,
                Score = score
            });
        }

        Console.WriteLine($"Successfully processed {response.Count} results");
        return Results.Ok(response);
    }
    catch (Exception ex)
    {
        Console.WriteLine($"Search error: {ex.GetType().Name}: {ex.Message}");
        if (ex.InnerException != null)
            Console.WriteLine($"Inner: {ex.InnerException.Message}");

        return Results.Problem($"Search error: {ex.Message}");
    }
});
#endregion

app.Run();

#region Request DTO

public sealed class IngestRequest
{
    public string? CsvPath { get; set; }
    public int? MaxRows { get; set; }
}

#endregion

#region Vector record model

public sealed class SupportTicketRecord
{
    [VectorStoreKey]
    public int TicketId { get; set; }
    [VectorStoreData] public string TicketSubject { get; set; } = "";
    [VectorStoreData] public string TicketDescription { get; set; } = "";
    [VectorStoreData] public string ProductPurchased { get; set; } = "";
    [VectorStoreData] public string TicketPriority { get; set; } = "";
    [VectorStoreData] public string TicketStatus { get; set; } = "";
    [VectorStoreData] public string TicketChannel { get; set; } = "";
    [VectorStoreData] public double? CustomerSatisfactionRating { get; set; }

    [VectorStoreVector(768, DistanceFunction = DistanceFunction.CosineDistance)]
    public ReadOnlyMemory<float> Embedding { get; set; }
}
#endregion

#region CSV schema

public sealed class SupportTicketCsvRow
{
    public int TicketId { get; set; }
    public string? ProductPurchased { get; set; }
    public string? TicketSubject { get; set; }
    public string? TicketDescription { get; set; }
    public string? TicketStatus { get; set; }
    public string? TicketPriority { get; set; }
    public string? TicketChannel { get; set; }
    public string? Resolution { get; set; }

    public double? CustomerSatisfactionRating { get; set; }
}

public sealed class SupportTicketCsvRowMap : ClassMap<SupportTicketCsvRow>
{
    public SupportTicketCsvRowMap()
    {
        Map(m => m.TicketId).Name("ticketid");
        Map(m => m.ProductPurchased).Optional().Name("productpurchased");
        Map(m => m.TicketSubject).Optional().Name("ticketsubject");
        Map(m => m.TicketDescription).Optional().Name("ticketdescription");
        Map(m => m.TicketStatus).Optional().Name("ticketstatus");
        Map(m => m.TicketPriority).Optional().Name("ticketpriority");
        Map(m => m.TicketChannel).Optional().Name("ticketchannel");
        Map(m => m.Resolution).Optional().Name("resolution");
        Map(m => m.CustomerSatisfactionRating).Optional().Name("customersatisfactionrating");
    }
}

#endregion

#region Ollama embedding client

public sealed class OllamaEmbeddingClient
{
    private readonly HttpClient _http;
    private readonly string _model;

    public OllamaEmbeddingClient(HttpClient http, string model)
    {
        _http = http;
        _model = model;
    }

    public async Task<float[]> EmbedAsync(string text, CancellationToken ct = default)
    {
        var payload = new { model = _model, input = text };

        using var resp = await _http.PostAsJsonAsync("/api/embed", payload, ct);
        resp.EnsureSuccessStatusCode();

        var data = await resp.Content.ReadFromJsonAsync<OllamaEmbedResponse>(cancellationToken: ct);
        if (data?.Embeddings == null || data.Embeddings.Length == 0 || data.Embeddings[0].Length == 0)
            throw new InvalidOperationException("Ollama returned empty embedding.");

        return data.Embeddings[0];
    }

    private sealed class OllamaEmbedResponse
    {
        public float[][] Embeddings { get; set; } = Array.Empty<float[]>();
    }
}

#endregion

#region Helper (handles EnsureCollectionExistsAsync overloads)

static class VectorStoreHelpers
{
    public static async Task EnsureCollectionExistsAsync(object collection)
    {
        var t = collection.GetType();

        // Prefer EnsureCollectionExistsAsync, fall back to CreateCollectionIfNotExistsAsync
        var m = t.GetMethods(BindingFlags.Instance | BindingFlags.Public)
                 .FirstOrDefault(x => x.Name == "EnsureCollectionExistsAsync")
             ?? t.GetMethods(BindingFlags.Instance | BindingFlags.Public)
                 .FirstOrDefault(x => x.Name == "CreateCollectionIfNotExistsAsync");

        if (m == null)
            throw new MissingMethodException("No collection creation method found on this connector version.");

        await InvokeTaskWithDefaults(collection, m);
    }

    public static async Task UpsertAsync(object collection, object record)
    {
        var t = collection.GetType();
        var rt = record.GetType();

        // Try non-generic UpsertAsync(record[, ct])
        var m = t.GetMethod("UpsertAsync", new[] { rt })
             ?? t.GetMethod("UpsertAsync", new[] { rt, typeof(CancellationToken) });

        // If the connector uses a generic UpsertAsync<TRecord>(TRecord record[, ct]), close it.
        if (m == null)
        {
            m = t.GetMethods(BindingFlags.Instance | BindingFlags.Public)
                 .FirstOrDefault(x => x.Name == "UpsertAsync" && x.IsGenericMethodDefinition);

            if (m != null)
            {
                m = m.MakeGenericMethod(rt);
            }
        }

        if (m == null)
            throw new MissingMethodException("No compatible UpsertAsync method found on this connector version.");

        await InvokeTaskWithDefaults(collection, m, record);
    }

    public static IAsyncEnumerable<dynamic> SearchTopK(object collection, float[] vector, int topK)
    {
        var t = collection.GetType();

        // Get the generic SearchAsync method
        var searchMethod = t.GetMethods(BindingFlags.Instance | BindingFlags.Public)
            .FirstOrDefault(m => m.Name == "SearchAsync" && m.IsGenericMethodDefinition);

        if (searchMethod == null)
            throw new MissingMethodException("SearchAsync generic method not found");

        Console.WriteLine("Found generic SearchAsync method");

        // Try with ReadOnlyMemory<float> first (most common)
        try
        {
            var closedMethod = searchMethod.MakeGenericMethod(typeof(ReadOnlyMemory<float>));

            // Get VectorSearchOptions<SupportTicketRecord> type
            var recordType = t.GetGenericArguments()[1]; // SupportTicketRecord
            var optionsType = typeof(VectorSearchOptions<>).MakeGenericType(recordType);

            // Create options instance and set Top
            var options = Activator.CreateInstance(optionsType);
            var topProp = optionsType.GetProperty("Top");
            topProp?.SetValue(options, topK);

            Console.WriteLine($"Invoking SearchAsync<ReadOnlyMemory<float>> with top={topK}");

            var args = new object[]
            {
            new ReadOnlyMemory<float>(vector),
            topK,
            options!,
            CancellationToken.None
            };

            return (IAsyncEnumerable<dynamic>)closedMethod.Invoke(collection, args)!;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"ReadOnlyMemory<float> attempt failed: {ex.Message}");
        }

        // Try with float[] as fallback
        try
        {
            var closedMethod = searchMethod.MakeGenericMethod(typeof(float[]));

            var recordType = t.GetGenericArguments()[1];
            var optionsType = typeof(VectorSearchOptions<>).MakeGenericType(recordType);

            var options = Activator.CreateInstance(optionsType);
            var topProp = optionsType.GetProperty("Top");
            topProp?.SetValue(options, topK);

            Console.WriteLine($"Invoking SearchAsync<float[]> with top={topK}");

            var args = new object[]
            {
            vector,
            topK,
            options!,
            CancellationToken.None
            };

            return (IAsyncEnumerable<dynamic>)closedMethod.Invoke(collection, args)!;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"float[] attempt failed: {ex.Message}");
            throw new InvalidOperationException($"Could not invoke SearchAsync with either ReadOnlyMemory<float> or float[]: {ex.Message}", ex);
        }
    }


    private static async Task InvokeTaskWithDefaults(object target, MethodInfo method, params object[] explicitArgs)
    {
        var ps = method.GetParameters();
        var args = new object?[ps.Length];

        for (int i = 0; i < ps.Length; i++)
        {
            if (i < explicitArgs.Length)
            {
                args[i] = explicitArgs[i];
                continue;
            }

            var pt = ps[i].ParameterType;

            if (pt == typeof(CancellationToken)) args[i] = CancellationToken.None;
            else if (pt == typeof(bool)) args[i] = false;
            else if (pt == typeof(int)) args[i] = 0;
            else args[i] = Type.Missing;
        }

        var result = method.Invoke(target, args);

        if (result is Task task)
        {
            await task;
            return;
        }

        throw new InvalidOperationException($"{method.Name} did not return a Task.");
    }
}


#endregion