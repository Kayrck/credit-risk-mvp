fetch('/api/chart')
  .then(resp => resp.json())
  .then(data => {
    const ctx = document.getElementById('chart').getContext('2d');
    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: data.labels,
        datasets: [{
          label: 'Contagem de clientes por faixa de risco',
          data: data.counts
        }]
      },
      options: {
        responsive: true
      }
    });
  })
  .catch(err => console.error('Erro ao carregar chart data', err));
